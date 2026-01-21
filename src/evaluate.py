"""
Inference and evaluation script for fine-tuned LLaVA-NeXT model.

This script provides utilities for:
1. Running inference on single images or batches
2. Evaluating model performance on test set
3. Interactive demo for multi-task prediction
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Optional
import json

import torch
import numpy as np
from PIL import Image
from transformers import AutoTokenizer, AutoModelForVision2Seq
from peft import PeftModel

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import NYUDepthV2Dataset, create_dataloaders


# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


class MultiTaskInference:
    """
    Inference wrapper for fine-tuned LLaVA-NeXT model.
    """

    def __init__(self, model_path, tokenizer_path=None, device="cuda"):
        """
        Load fine-tuned model for inference.

        Args:
            model_path: Path to fine-tuned model
            tokenizer_path: Path to tokenizer (defaults to model_path)
            device: Device to run inference on
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        # Load tokenizer
        tokenizer_path = tokenizer_path or model_path
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        logger.info(f"Loading model from {model_path}")
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )

        # Check if it's a PEFT model
        if os.path.exists(os.path.join(model_path, "adapter_config.json")):
            logger.info("Loading PEFT/LoRA adapters...")
            base_model_path = os.path.join(model_path, "base_model")
            if os.path.exists(base_model_path):
                self.model = AutoModelForVision2Seq.from_pretrained(
                    base_model_path,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True
                )
                self.model = PeftModel.from_pretrained(self.model, model_path)

        self.model.eval()
        logger.info("Model loaded successfully!")

    def generate(self, prompt, max_length=256, temperature=0.7, top_p=0.9):
        """
        Generate text from a prompt.

        Args:
            prompt: Input prompt text
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter

        Returns:
            Generated text
        """
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text

    def predict_environment(self, image_or_description):
        """
        Task 1: Environment Recognition
        Predict the type of room/environment.

        Args:
            image_or_description: Either an image tensor or text description

        Returns:
            Predicted environment type
        """
        prompt = f"Question: What type of room is this? Answer: This is a"
        result = self.generate(prompt, max_length=50, temperature=0.3)
        return result

    def grounding(self, image_or_description, object_query):
        """
        Task 2: Grounding
        Locate objects in the scene based on text description.

        Args:
            image_or_description: Image or description
            object_query: Text description of object to locate

        Returns:
            Grounding result (coordinates or description)
        """
        prompt = f"Question: Where is the {object_query} in this image? Answer:"
        result = self.generate(prompt, max_length=128, temperature=0.5)
        return result

    def counting(self, image_or_description, object_type):
        """
        Task 3: Counting
        Count objects of a specified type in the scene.

        Args:
            image_or_description: Image or description
            object_type: Type of object to count

        Returns:
            Count result
        """
        prompt = f"Question: How many {object_type} are in this image? Answer:"
        result = self.generate(prompt, max_length=50, temperature=0.3)
        return result

    def vqa(self, image_or_description, question):
        """
        Task 4: Visual Question Answering
        Answer questions about visual content.

        Args:
            image_or_description: Image or description
            question: Question to answer

        Returns:
            Answer to the question
        """
        prompt = f"Question: {question} Answer:"
        result = self.generate(prompt, max_length=128, temperature=0.5)
        return result


def evaluate_on_dataset(model_path, data_path, output_file):
    """
    Evaluate model on test dataset.

    Args:
        model_path: Path to fine-tuned model
        data_path: Path to NYU dataset
        output_file: Path to save evaluation results
    """
    logger.info("Loading model...")
    inference = MultiTaskInference(model_path)

    logger.info("Loading test dataset...")
    test_dataset = NYUDepthV2Dataset(
        data_path,
        split='test',
        max_samples=None
    )

    results = []

    logger.info(f"Evaluating on {len(test_dataset)} samples...")

    for i in range(len(test_dataset)):
        sample = test_dataset[i]
        scene_name = sample['scene_name']

        # Run predictions for each task
        result = {
            'idx': sample['idx'],
            'ground_truth_scene': scene_name,
            'predictions': {}
        }

        # Task 1: Environment Recognition
        env_pred = inference.predict_environment(scene_name)
        result['predictions']['environment'] = env_pred

        # Task 2: Grounding
        grounding_pred = inference.grounding(scene_name, "furniture")
        result['predictions']['grounding'] = grounding_pred

        # Task 3: Counting
        counting_pred = inference.counting(scene_name, "chairs")
        result['predictions']['counting'] = counting_pred

        # Task 4: VQA
        vqa_pred = inference.vqa(scene_name, "What is the main purpose of this room?")
        result['predictions']['vqa'] = vqa_pred

        results.append(result)

        if (i + 1) % 10 == 0:
            logger.info(f"Processed {i + 1}/{len(test_dataset)} samples")

    # Save results
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to {output_path}")

    # Print summary
    logger.info("\n" + "="*50)
    logger.info("Evaluation Summary")
    logger.info("="*50)
    logger.info(f"Total samples: {len(results)}")
    logger.info(f"Results saved to: {output_path}")


def interactive_demo(model_path):
    """
    Run interactive inference demo.

    Args:
        model_path: Path to fine-tuned model
    """
    logger.info("Loading model...")
    inference = MultiTaskInference(model_path)

    print("\n" + "="*50)
    print("Multi-Task Inference Demo")
    print("="*50)
    print("Available tasks:")
    print("  1. Environment Recognition - Predict room type")
    print("  2. Grounding - Locate objects in scene")
    print("  3. Counting - Count objects")
    print("  4. VQA - Answer questions about the scene")
    print("  q. Quit")
    print("="*50 + "\n")

    while True:
        task = input("Select task (1-4, or q to quit): ").strip()

        if task == 'q':
            print("Goodbye!")
            break

        if task == '1':
            # Environment Recognition
            description = input("Enter scene description (or press Enter for default): ").strip()
            if not description:
                description = "A room with a bed and nightstand"
            result = inference.predict_environment(description)
            print(f"\nPrediction: {result}\n")

        elif task == '2':
            # Grounding
            description = input("Enter scene description (or press Enter for default): ").strip()
            if not description:
                description = "A kitchen scene"
            obj = input("Enter object to locate: ").strip()
            if not obj:
                obj = "refrigerator"
            result = inference.grounding(description, obj)
            print(f"\nGrounding result: {result}\n")

        elif task == '3':
            # Counting
            description = input("Enter scene description (or press Enter for default): ").strip()
            if not description:
                description = "A dining room"
            obj = input("Enter object type to count: ").strip()
            if not obj:
                obj = "chairs"
            result = inference.counting(description, obj)
            print(f"\nCounting result: {result}\n")

        elif task == '4':
            # VQA
            description = input("Enter scene description (or press Enter for default): ").strip()
            if not description:
                description = "A living room with a sofa and TV"
            question = input("Enter your question: ").strip()
            if not question:
                question = "What furniture is in this room?"
            result = inference.vqa(description, question)
            print(f"\nAnswer: {result}\n")

        else:
            print("Invalid selection. Please try again.\n")


def main():
    parser = argparse.ArgumentParser(
        description="Inference and evaluation for fine-tuned LLaVA-NeXT"
    )

    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to fine-tuned model"
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="NYU_depth_v2_labeled/nyu_depth_v2_labeled.mat",
        help="Path to NYU Depth V2 dataset"
    )

    parser.add_argument(
        "--output-file",
        type=str,
        default="logs/evaluation_results.json",
        help="Path to save evaluation results"
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["eval", "demo"],
        default="demo",
        help="Mode: 'eval' for dataset evaluation, 'demo' for interactive demo"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on (cuda or cpu)"
    )

    args = parser.parse_args()

    if args.mode == "eval":
        evaluate_on_dataset(args.model_path, args.data_path, args.output_file)
    else:
        interactive_demo(args.model_path)


if __name__ == "__main__":
    main()
