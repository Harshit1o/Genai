"""
Utility Functions
================
Common helpers for the MagicBrush project.
"""

import os
import random
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
import yaml
from PIL import Image


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(config_path: str = "config/train_config.yaml") -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def ensure_dir(path: str):
    """Create directory if it doesn't exist."""
    Path(path).mkdir(parents=True, exist_ok=True)


def save_images_grid(
    images: list,
    titles: list,
    save_path: str,
    nrow: int = 3,
    figsize: Tuple[int, int] = (15, 5),
):
    """
    Save a grid of images with titles.
    
    Args:
        images: List of PIL Images or torch tensors
        titles: List of title strings
        save_path: Path to save the figure
        nrow: Number of images per row
        figsize: Figure size
    """
    import matplotlib.pyplot as plt

    n = len(images)
    ncol = nrow
    nrow_actual = (n + ncol - 1) // ncol

    fig, axes = plt.subplots(nrow_actual, ncol, figsize=figsize)
    if nrow_actual == 1:
        axes = [axes] if ncol == 1 else axes
    else:
        axes = axes.flatten()

    for i, (img, title) in enumerate(zip(images, titles)):
        if isinstance(img, torch.Tensor):
            # Denormalize from [-1, 1] to [0, 1]
            img = (img.cpu().float() + 1) / 2
            img = img.clamp(0, 1)
            img = img.permute(1, 2, 0).numpy()

        axes[i].imshow(img)
        axes[i].set_title(title, fontsize=10, wrap=True)
        axes[i].axis("off")

    # Hide unused axes
    for i in range(n, len(axes) if isinstance(axes, list) else axes.shape[0]):
        axes[i].axis("off")

    plt.tight_layout()
    ensure_dir(os.path.dirname(save_path))
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved image grid to {save_path}")


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a tensor [-1, 1] to PIL Image."""
    tensor = (tensor.cpu().float() + 1) / 2
    tensor = tensor.clamp(0, 1)
    tensor = tensor.permute(1, 2, 0).numpy()
    tensor = (tensor * 255).astype(np.uint8)
    return Image.fromarray(tensor)


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert a PIL Image to tensor [-1, 1]."""
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    return transform(image)


def get_device() -> torch.device:
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """
    Count model parameters.
    
    Returns:
        (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def format_params(num: int) -> str:
    """Format parameter count for display."""
    if num >= 1e9:
        return f"{num / 1e9:.2f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    return str(num)


def log_gpu_memory():
    """Log GPU memory usage."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
