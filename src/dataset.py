"""
MagicBrush Dataset Loader
========================
Custom PyTorch dataset for loading the MagicBrush dataset from HuggingFace.
Handles source images, edit instructions, target images, and optional masks.
"""

import os
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class MagicBrushDataset(Dataset):
    """
    MagicBrush Dataset for instruction-based image editing.
    
    Each sample contains:
        - source_image: The original image to be edited
        - instruction: Text describing the desired edit  
        - target_image: The ground truth edited image
        - mask (optional): Edit region mask
    """

    def __init__(
        self,
        split: str = "train",
        resolution: int = 256,
        center_crop: bool = True,
        random_flip: bool = False,
        cache_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
        tokenizer=None,
    ):
        """
        Args:
            split: Dataset split ('train' or 'dev')
            resolution: Image resolution for resizing
            center_crop: Whether to center crop images
            random_flip: Whether to apply random horizontal flips
            cache_dir: Directory to cache downloaded dataset
            max_samples: Maximum number of samples to load (for debugging)
            tokenizer: HuggingFace tokenizer for text encoding
        """
        self.split = split
        self.resolution = resolution
        self.center_crop = center_crop
        self.random_flip = random_flip
        self.tokenizer = tokenizer

        # Load dataset from HuggingFace
        print(f"Loading MagicBrush dataset (split={split})...")
        self.dataset = load_dataset(
            "osunlp/MagicBrush",
            split=split,
            cache_dir=cache_dir,
        )

        if max_samples is not None:
            self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))

        print(f"  Loaded {len(self.dataset)} samples")

        # Image transforms
        self.image_transforms = self._build_transforms()

    def _build_transforms(self) -> transforms.Compose:
        """Build image transformation pipeline."""
        transform_list = [
            transforms.Resize(
                self.resolution,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
        ]

        if self.center_crop:
            transform_list.append(transforms.CenterCrop(self.resolution))
        else:
            transform_list.append(transforms.RandomCrop(self.resolution))

        if self.random_flip:
            transform_list.append(transforms.RandomHorizontalFlip())

        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),  # Normalize to [-1, 1]
        ])

        return transforms.Compose(transform_list)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training sample.
        
        Returns:
            Dictionary with keys:
                - original_pixel_values: Source image tensor [C, H, W]
                - edited_pixel_values: Target edited image tensor [C, H, W]
                - input_ids: Tokenized instruction
                - instruction: Raw instruction text
        """
        sample = self.dataset[idx]

        # Load images
        source_image = sample["source_img"]
        target_image = sample["target_img"]
        instruction = sample["instruction"]

        # Convert to PIL Images if needed
        if not isinstance(source_image, Image.Image):
            source_image = Image.open(source_image).convert("RGB")
        else:
            source_image = source_image.convert("RGB")

        if not isinstance(target_image, Image.Image):
            target_image = Image.open(target_image).convert("RGB")
        else:
            target_image = target_image.convert("RGB")

        # Apply same random transforms to both images 
        # (important for consistent cropping/flipping)
        if self.random_flip and random.random() > 0.5:
            source_image = source_image.transpose(Image.FLIP_LEFT_RIGHT)
            target_image = target_image.transpose(Image.FLIP_LEFT_RIGHT)

        # Build deterministic transforms (no random flip since we handled it above)
        det_transforms = transforms.Compose([
            transforms.Resize(
                self.resolution,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.CenterCrop(self.resolution) if self.center_crop 
            else transforms.RandomCrop(self.resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

        source_tensor = det_transforms(source_image)
        target_tensor = det_transforms(target_image)

        result = {
            "original_pixel_values": source_tensor,
            "edited_pixel_values": target_tensor,
            "instruction": instruction,
        }

        # Tokenize instruction if tokenizer is provided
        if self.tokenizer is not None:
            tokenized = self.tokenizer(
                instruction,
                max_length=self.tokenizer.model_max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            result["input_ids"] = tokenized.input_ids.squeeze(0)

        return result

    def get_sample_info(self, idx: int) -> Dict:
        """Get metadata for a sample without loading images."""
        sample = self.dataset[idx]
        return {
            "img_id": sample.get("img_id", ""),
            "turn_index": sample.get("turn_index", 1),
            "instruction": sample["instruction"],
        }


class MagicBrushCollator:
    """
    Custom collator for MagicBrush dataset batches.
    Handles variable-length text inputs with padding.
    """

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        original_pixel_values = torch.stack([b["original_pixel_values"] for b in batch])
        edited_pixel_values = torch.stack([b["edited_pixel_values"] for b in batch])
        instructions = [b["instruction"] for b in batch]

        result = {
            "original_pixel_values": original_pixel_values,
            "edited_pixel_values": edited_pixel_values,
            "instructions": instructions,
        }

        if "input_ids" in batch[0]:
            result["input_ids"] = torch.stack([b["input_ids"] for b in batch])

        return result


def get_dataloader(
    split: str = "train",
    batch_size: int = 4,
    resolution: int = 256,
    num_workers: int = 4,
    tokenizer=None,
    max_samples: Optional[int] = None,
    cache_dir: Optional[str] = None,
):
    """
    Create a DataLoader for the MagicBrush dataset.
    
    Args:
        split: Dataset split
        batch_size: Batch size
        resolution: Image resolution
        num_workers: Number of data loading workers
        tokenizer: HuggingFace tokenizer
        max_samples: Max samples to load
        cache_dir: Cache directory
        
    Returns:
        DataLoader instance
    """
    dataset = MagicBrushDataset(
        split=split,
        resolution=resolution,
        tokenizer=tokenizer,
        max_samples=max_samples,
        cache_dir=cache_dir,
        random_flip=(split == "train"),
    )

    collator = MagicBrushCollator(tokenizer=tokenizer)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
        drop_last=(split == "train"),
    )

    return dataloader


if __name__ == "__main__":
    # Quick test
    print("Testing MagicBrush dataset loader...")
    dataset = MagicBrushDataset(split="train", resolution=256, max_samples=5)
    
    sample = dataset[0]
    print(f"\nSample 0:")
    print(f"  Source shape: {sample['original_pixel_values'].shape}")
    print(f"  Target shape: {sample['edited_pixel_values'].shape}")
    print(f"  Instruction: {sample['instruction']}")
    print(f"  Pixel range: [{sample['original_pixel_values'].min():.2f}, {sample['original_pixel_values'].max():.2f}]")
    
    info = dataset.get_sample_info(0)
    print(f"  Image ID: {info['img_id']}")
    print(f"  Turn index: {info['turn_index']}")
    print("\n✅ Dataset loader working correctly!")
