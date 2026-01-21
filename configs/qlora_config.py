"""
QLoRA (Quantized Low-Rank Adaptation) Configuration for LLaVA-NeXT fine-tuning.

QLoRA allows efficient fine-tuning of large language models by:
1. Freezing the main model weights
2. Adding small trainable adapter layers (LoRA)
3. Using 4-bit quantization to reduce memory usage
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class QLoRAConfig:
    """Configuration for QLoRA fine-tuning."""

    # Model settings
    model_name_or_path: str = "models/llava-hf/llama3-llava-next-8b-hf"
    trust_remote_code: bool = True

    # LoRA settings
    use_lora: bool = True
    lora_r: int = 64  # LoRA rank (higher = more parameters but better capacity)
    lora_alpha: int = 16  # LoRA alpha (scaling factor)
    lora_dropout: float = 0.05  # Dropout for LoRA layers
    lora_target_modules: List[str] = None  # Modules to apply LoRA to

    # Quantization settings
    load_in_4bit: bool = True
    load_in_8bit: bool = False
    bnb_4bit_compute_dtype: str = "float16"  # or "bfloat16"
    bnb_4bit_quant_type: str = "nf4"  # "nf4" or "fp4"
    bnb_4bit_use_double_quant: bool = True

    # Training settings
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 4  # Effective batch size = batch_size * grad_accum * num_gpus
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    max_grad_norm: float = 0.3

    # Sequence settings
    max_length: int = 512

    # Multi-task settings
    use_multi_task: bool = True
    task_weights: dict = None  # Will be set to default if None

    # Data settings
    data_path: str = "NYU_depth_v2_labeled/nyu_depth_v2_labeled.mat"
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    preprocessing_num_workers: int = 4

    # Output settings
    output_dir: str = "./checkpoints"
    overwrite_output_dir: bool = True
    save_total_limit: int = 3

    # Device settings
    device: str = "cuda"  # "cuda" or "cpu"
    fp16: bool = True
    bf16: bool = False

    # Miscellaneous
    seed: int = 42
    resume_from_checkpoint: Optional[str] = None
    report_to: List[str] = field(default_factory=list)  # Empty list to disable all logging (e.g., wandb, tensorboard)

    def __post_init__(self):
        """Set default values after initialization."""
        if self.lora_target_modules is None:
            # Default LoRA target modules for LLaVA/LLM models
            self.lora_target_modules = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]

        if self.task_weights is None:
            self.task_weights = {
                'environment': 0.3,
                'grounding': 0.3,
                'counting': 0.2,
                'vqa': 0.2
            }

    @property
    def effective_batch_size(self):
        """Calculate the effective batch size."""
        return (
            self.per_device_train_batch_size
            * self.gradient_accumulation_steps
        )

    def to_dict(self):
        """Convert config to dictionary."""
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict):
        """Create config from dictionary."""
        return cls(**config_dict)


# Default configuration presets
def get_default_qlora_config():
    """Get default QLoRA configuration for LLaVA-NeXT fine-tuning."""
    return QLoRAConfig()


def get_debug_config():
    """Get configuration for quick debugging/testing."""
    config = QLoRAConfig()
    config.num_train_epochs = 1
    config.max_train_samples = 50
    config.max_eval_samples = 20
    config.per_device_train_batch_size = 1
    config.gradient_accumulation_steps = 2
    config.logging_steps = 5
    config.save_steps = 100
    return config


def get_production_config():
    """Get configuration for production training."""
    config = QLoRAConfig()
    config.num_train_epochs = 5
    config.lora_r = 128  # Higher rank for better adaptation
    config.per_device_train_batch_size = 4
    config.gradient_accumulation_steps = 4
    return config


if __name__ == "__main__":
    # Print default configuration
    config = get_default_qlora_config()
    print("Default QLoRA Configuration:")
    print("=" * 50)
    for key, value in config.to_dict().items():
        print(f"{key}: {value}")
