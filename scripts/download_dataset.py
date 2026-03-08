"""
Download MagicBrush Dataset
============================
Downloads the MagicBrush dataset from HuggingFace and optionally
saves it to local disk for faster subsequent loading.

Usage:
    python scripts/download_dataset.py
    python scripts/download_dataset.py --cache_dir ./data/cache --explore
"""

import argparse
import os
import sys
from pathlib import Path

from datasets import load_dataset
from PIL import Image


def download_magicbrush(cache_dir: str = "./data/cache", explore: bool = False):
    """
    Download the MagicBrush dataset from HuggingFace.
    
    Args:
        cache_dir: Directory to cache the downloaded dataset
        explore: Whether to print dataset statistics and save sample images
    """
    print("=" * 60)
    print("📦 Downloading MagicBrush Dataset")
    print("=" * 60)
    print(f"Source: osunlp/MagicBrush (HuggingFace)")
    print(f"Cache directory: {cache_dir}")
    print()

    # Download train split
    print("Downloading training set...")
    train_dataset = load_dataset(
        "osunlp/MagicBrush",
        split="train",
        cache_dir=cache_dir,
    )
    print(f"  ✅ Training set: {len(train_dataset)} samples")

    # Download dev split
    print("Downloading development set...")
    dev_dataset = load_dataset(
        "osunlp/MagicBrush",
        split="dev",
        cache_dir=cache_dir,
    )
    print(f"  ✅ Development set: {len(dev_dataset)} samples")

    print(f"\n📊 Dataset Summary:")
    print(f"  Total training samples: {len(train_dataset)}")
    print(f"  Total dev samples: {len(dev_dataset)}")
    print(f"  Columns: {train_dataset.column_names}")

    if explore:
        _explore_dataset(train_dataset, dev_dataset, cache_dir)

    print("\n✅ Download complete!")
    return train_dataset, dev_dataset


def _explore_dataset(train_dataset, dev_dataset, cache_dir):
    """Print detailed statistics and save sample images."""
    print("\n" + "=" * 60)
    print("🔍 Dataset Exploration")
    print("=" * 60)

    # Analyze instructions
    instructions = train_dataset["instruction"]
    
    # Instruction length statistics
    lengths = [len(inst.split()) for inst in instructions]
    print(f"\n📝 Instruction Statistics:")
    print(f"  Average word count: {sum(lengths) / len(lengths):.1f}")
    print(f"  Min words: {min(lengths)}")
    print(f"  Max words: {max(lengths)}")
    
    # Turn index distribution
    if "turn_index" in train_dataset.column_names:
        turn_indices = train_dataset["turn_index"]
        from collections import Counter
        turn_counts = Counter(turn_indices)
        print(f"\n🔄 Turn Index Distribution:")
        for turn, count in sorted(turn_counts.items()):
            print(f"  Turn {turn}: {count} samples ({count/len(train_dataset)*100:.1f}%)")

    # Sample instructions
    print(f"\n📋 Sample Instructions (first 10):")
    for i in range(min(10, len(instructions))):
        print(f"  {i+1}. \"{instructions[i]}\"")

    # Save sample images
    sample_dir = os.path.join(cache_dir, "samples")
    Path(sample_dir).mkdir(parents=True, exist_ok=True)

    print(f"\n💾 Saving sample images to {sample_dir}/")
    for i in range(min(5, len(train_dataset))):
        sample = train_dataset[i]

        # Save source image
        source = sample["source_img"]
        if isinstance(source, Image.Image):
            source.save(os.path.join(sample_dir, f"sample_{i}_source.png"))

        # Save target image
        target = sample["target_img"]
        if isinstance(target, Image.Image):
            target.save(os.path.join(sample_dir, f"sample_{i}_target.png"))

        # Save info
        info_path = os.path.join(sample_dir, f"sample_{i}_info.txt")
        with open(info_path, "w") as f:
            f.write(f"Instruction: {sample['instruction']}\n")
            f.write(f"Image ID: {sample.get('img_id', 'N/A')}\n")
            f.write(f"Turn Index: {sample.get('turn_index', 'N/A')}\n")

        print(f"  Sample {i}: \"{sample['instruction'][:60]}...\"")

    print(f"\n  Saved {min(5, len(train_dataset))} sample triplets to {sample_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Download MagicBrush dataset")
    parser.add_argument(
        "--cache_dir", type=str, default="./data/cache",
        help="Directory to cache downloaded data",
    )
    parser.add_argument(
        "--explore", action="store_true",
        help="Print statistics and save sample images",
    )
    args = parser.parse_args()

    download_magicbrush(cache_dir=args.cache_dir, explore=args.explore)


if __name__ == "__main__":
    main()
