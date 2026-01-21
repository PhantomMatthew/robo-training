"""
Download LLaVA-NeXT model from ModelScope.

LLaVA-NeXT (Large Language and Vision Assistant) is a multimodal model
that combines a vision encoder with a language model for visual understanding.
"""

import os
from modelscope import snapshot_download
import argparse


def download_llava_next(model_name="llava-hf/llama3-llava-next-8b-hf", output_dir="./models"):
    """
    Download LLaVA-NeXT from ModelScope.

    Args:
        model_name: ModelScope model ID
        output_dir: Directory to save the model
    """
    # Available ModelScope models for LLaVA-NeXT:
    # - llava-hf/llama3-llava-next-8b-hf: 8B Llama3 version (recommended for QLoRA)
    # - AI-ModelScope/llama3-llava-next-8b: Alternative 8B version
    # - swift/llama3-llava-next-8b-hf: Swift 8B version
    # - llava-hf/llava-v1.6-vicuna-13b-hf: 13B version (more capable, slower)
    # - AI-ModelScope/llava-next-72b-hf: 72B version (largest)

    # For training with QLoRA, the 8B version is recommended
    model_id = model_name

    print(f"Downloading LLaVA-NeXT model: {model_id}")
    print(f"Output directory: {output_dir}")

    # Download the model
    model_dir = snapshot_download(
        model_id,
        cache_dir=output_dir,
        revision="master"
    )

    print(f"\nModel downloaded successfully to: {model_dir}")

    # Calculate model size
    total_size = 0
    for root, dirs, files in os.walk(model_dir):
        for file in files:
            file_path = os.path.join(root, file)
            if os.path.isfile(file_path):
                total_size += os.path.getsize(file_path)

    print(f"Model size: {total_size / (1024**3):.2f} GB")

    return model_dir


def main():
    parser = argparse.ArgumentParser(description="Download LLaVA-NeXT from ModelScope")
    parser.add_argument(
        "--model",
        type=str,
        default="llava-hf/llama3-llava-next-8b-hf",
        help="ModelScope model ID (default: llava-hf/llama3-llava-next-8b-hf)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models",
        help="Output directory for downloaded model (default: ./models)"
    )

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)

    # Download the model
    model_dir = download_llava_next(args.model, args.output_dir)

    print("\n" + "="*50)
    print("Download complete!")
    print("="*50)
    print(f"Model path: {model_dir}")
    print("\nYou can now use this model for training with:")
    print(f"python src/train.py --model-path {model_dir}")


if __name__ == "__main__":
    main()
