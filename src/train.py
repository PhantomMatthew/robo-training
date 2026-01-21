"""
Training script for LLaVA-NeXT fine-tuning with QLoRA on NYU Depth V2 dataset.

This script implements multi-task learning for:
1. Environment Recognition: Classify home environment types
2. Grounding: Locate objects in scenes
3. Counting: Count objects in scenes
4. VQA: Answer visual questions
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoProcessor,
    AutoModelForVision2Seq,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.qlora_config import QLoRAConfig
from src.dataset import create_dataloaders, MultiTaskNYUWrapper


# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


class MultiTaskTrainer(Trainer):
    """
    Custom trainer for multi-task learning with different loss weights.
    """

    def __init__(self, task_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.task_weights = task_weights or {
            'environment': 0.3,
            'grounding': 0.3,
            'counting': 0.2,
            'vqa': 0.2
        }

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute multi-task loss with weighted averaging.
        """
        # Forward pass
        outputs = model(**inputs)
        logits = outputs.logits

        # Get labels
        labels = inputs.get("labels")

        # Compute standard language modeling loss
        loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )

        # In a full implementation, you would compute task-specific losses here
        # For now, we use the standard LM loss which will be adapted through QLoRA

        return (loss, outputs) if return_outputs else loss


def load_model_and_tokenizer(model_path, config: QLoRAConfig):
    """
    Load LLaVA-NeXT model and processor with QLoRA configuration.

    Args:
        model_path: Path to the model directory
        config: QLoRA configuration

    Returns:
        model, processor
    """
    logger.info(f"Loading model from {model_path}")

    # Load processor (includes both image and text processing)
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=config.trust_remote_code,
    )

    # Set pad token if not exists
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    # Configure quantization
    if config.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, config.bnb_4bit_compute_dtype),
            bnb_4bit_quant_type=config.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
        )
    elif config.load_in_8bit:
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    else:
        bnb_config = None

    # Load model
    model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=config.trust_remote_code,
        torch_dtype=torch.float16 if config.fp16 else torch.bfloat16 if config.bf16 else torch.float32,
    )

    # Prepare model for k-bit training
    if config.load_in_4bit or config.load_in_8bit:
        model = prepare_model_for_kbit_training(model)

    # Configure LoRA
    if config.use_lora:
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )

        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    logger.info("Model loaded successfully!")
    logger.info(f"Model dtype: {model.dtype}")
    logger.info(f"Device map: {model.hf_device_map}")

    return model, processor


class CustomDataCollator:
    """Custom data collator for multi-task training with LLaVA-NeXT."""

    def __init__(self, processor, max_length=2048):  # Increased max_length for image tokens
        self.processor = processor
        self.max_length = max_length

    def __call__(self, batch):
        """
        Collate batch into format expected by LLaVA-NeXT model.

        Args:
            batch: List of samples from dataset

        Returns:
            Dictionary of tensors including pixel_values and input_ids
        """
        import numpy as np
        from PIL import Image

        # Extract information from batch
        images = []
        texts = []

        for sample in batch:
            # Create prompt from sample
            scene_name = sample['scene_name']
            prompt = f"Question: What type of room is this? Answer: This is a {scene_name}."
            texts.append(prompt)

            # Convert image from CHW tensor (C, H, W) to PIL Image
            img_tensor = sample['image']  # Shape: (3, H, W), range: [0, 1]
            img_np = img_tensor.permute(1, 2, 0).numpy()  # CHW -> HWC
            img_np = (img_np * 255).astype(np.uint8)  # [0, 1] -> [0, 255]
            pil_img = Image.fromarray(img_np)
            images.append(pil_img)

        # Use the processor's __call__ method directly to handle both images and text
        # This will automatically expand <image> tokens to match the number of patches
        prompts = [f"<image>\n{text}" for text in texts]

        # Call processor with both text and images
        # The processor will expand <image> tokens to match the number of image patches
        # IMPORTANT: Disable truncation to preserve all image tokens
        inputs = self.processor(
            images=images,
            text=prompts,
            return_tensors="pt",
            padding="longest",  # Pad to longest in batch
            truncation=False,  # Disable truncation to preserve all image tokens
        )

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        # No truncation - we disabled it in the processor call
        # The sequence length will be determined by the number of image patches + text

        # Create labels (same as input_ids for causal LM)
        labels = input_ids.clone()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": inputs["pixel_values"],
            "image_sizes": inputs.get("image_sizes"),
        }


def train(config: QLoRAConfig):
    """
    Main training function.

    Args:
        config: QLoRA configuration
    """
    # Set random seed
    torch.manual_seed(config.seed)

    # Create output directory
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    log_dir = output_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    # Load model and processor
    model, processor = load_model_and_tokenizer(
        config.model_name_or_path,
        config
    )

    # Create dataloaders
    logger.info("Creating dataloaders...")
    train_loader, eval_loader = create_dataloaders(
        mat_file_path=config.data_path,
        batch_size=config.per_device_train_batch_size,
        num_workers=config.preprocessing_num_workers,
        max_samples=config.max_train_samples
    )

    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Eval batches: {len(eval_loader)}")

    # Setup training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        save_total_limit=config.save_total_limit,
        max_grad_norm=config.max_grad_norm,
        fp16=config.fp16,
        bf16=config.bf16,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        report_to=config.report_to,
        seed=config.seed,
        dataloader_num_workers=config.preprocessing_num_workers,
        remove_unused_columns=False,
    )

    # Create data collator
    data_collator = CustomDataCollator(
        processor=processor,
        max_length=config.max_length
    )

    # Create trainer
    trainer = MultiTaskTrainer(
        model=model,
        args=training_args,
        train_dataset=train_loader.dataset,
        eval_dataset=eval_loader.dataset,
        data_collator=data_collator,
        task_weights=config.task_weights,
    )

    # Resume from checkpoint if specified
    if config.resume_from_checkpoint:
        logger.info(f"Resuming from checkpoint: {config.resume_from_checkpoint}")
        trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)
    else:
        logger.info("Starting training...")
        trainer.train()

    # Save final model
    logger.info("Saving final model...")
    trainer.save_model(str(output_dir / "final_model"))
    processor.save_pretrained(str(output_dir / "final_model"))

    logger.info("Training complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Train LLaVA-NeXT with QLoRA on NYU Depth V2 dataset"
    )

    # Model arguments
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/llava-hf/llama3-llava-next-8b-hf",
        help="Path to LLaVA-NeXT model"
    )

    # Data arguments
    parser.add_argument(
        "--data-path",
        type=str,
        default="NYU_depth_v2_labeled/nyu_depth_v2_labeled.mat",
        help="Path to NYU Depth V2 .mat file"
    )

    # Training arguments
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./checkpoints",
        help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size per device"
    )
    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=4,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Limit training samples (for debugging)"
    )

    # LoRA arguments
    parser.add_argument(
        "--lora-r",
        type=int,
        default=64,
        help="LoRA rank"
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="LoRA alpha"
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.05,
        help="LoRA dropout"
    )

    # Device arguments
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="Use FP16 mixed precision"
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        default=False,
        help="Use BF16 mixed precision"
    )

    # Other
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Resume from checkpoint"
    )

    args = parser.parse_args()

    # Create config from arguments
    config = QLoRAConfig(
        model_name_or_path=args.model_path,
        data_path=args.data_path,
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        max_train_samples=args.max_train_samples,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        fp16=args.fp16,
        bf16=args.bf16,
        seed=args.seed,
        resume_from_checkpoint=args.resume_from,
    )

    # Print configuration
    logger.info("="*50)
    logger.info("Training Configuration:")
    logger.info("="*50)
    for key, value in config.to_dict().items():
        logger.info(f"{key}: {value}")
    logger.info("="*50)

    # Start training
    train(config)


if __name__ == "__main__":
    main()
