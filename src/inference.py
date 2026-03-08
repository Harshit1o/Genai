"""
Inference Script for Instruction-Based Image Editing
====================================================
Loads a fine-tuned InstructPix2Pix model and edits images
based on text instructions.

Usage:
    python -m src.inference \
        --model_path ./outputs/magicbrush-instruct-pix2pix \
        --image input.jpg \
        --instruction "Make the sky sunset orange" \
        --output edited.jpg
        
    # Use pretrained MagicBrush model from HuggingFace:
    python -m src.inference \
        --model_path timbrooks/instruct-pix2pix \
        --image input.jpg \
        --instruction "Change the color of the car to red"
"""

import argparse
import os
import sys
import time
from typing import Optional

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from diffusers import StableDiffusionInstructPix2PixPipeline
from PIL import Image

from src.utils import ensure_dir, get_device


def load_pipeline(
    model_path: str,
    device: Optional[torch.device] = None,
    torch_dtype: torch.dtype = torch.float16,
) -> StableDiffusionInstructPix2PixPipeline:
    """
    Load the InstructPix2Pix pipeline.
    
    Args:
        model_path: Path to fine-tuned model or HuggingFace model ID
        device: Device to load model on
        torch_dtype: Model precision
        
    Returns:
        Loaded pipeline
    """
    if device is None:
        device = get_device()

    # MPS (Apple Silicon) workaround: enable CPU fallback for unsupported ops
    if device.type == "mps":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        torch_dtype = torch.float32  # MPS doesn't fully support float16
        print("MPS detected: enabled CPU fallback for unsupported ops")

    print(f"Loading model from: {model_path}")
    print(f"Device: {device}, dtype: {torch_dtype}")

    pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        safety_checker=None,
    )
    pipeline = pipeline.to(device)

    # Enable memory optimizations
    try:
        pipeline.enable_xformers_memory_efficient_attention()
        print("xFormers enabled")
    except Exception:
        print("xFormers not available, using default attention")

    # Enable CPU offload for low-VRAM GPUs (optional)
    # pipeline.enable_model_cpu_offload()

    print("Model loaded successfully! ✅")
    return pipeline


def edit_image(
    pipeline: StableDiffusionInstructPix2PixPipeline,
    image: Image.Image,
    instruction: str,
    num_inference_steps: int = 20,
    image_guidance_scale: float = 1.5,
    guidance_scale: float = 7.0,
    num_images: int = 1,
    seed: Optional[int] = None,
) -> list:
    """
    Edit an image based on a text instruction.
    
    Args:
        pipeline: Loaded InstructPix2Pix pipeline
        image: Source image to edit
        instruction: Text instruction describing the edit
        num_inference_steps: Number of denoising steps
        image_guidance_scale: How much to follow the source image (higher = more faithful)
        guidance_scale: How much to follow the text instruction (higher = stronger edit)
        num_images: Number of edited images to generate
        seed: Random seed for reproducibility
        
    Returns:
        List of edited PIL Images
    """
    generator = None
    if seed is not None:
        generator = torch.Generator(device=pipeline.device).manual_seed(seed)

    # Ensure image is RGB
    image = image.convert("RGB")

    print(f"\n🎨 Editing image with instruction: \"{instruction}\"")
    print(f"   Steps: {num_inference_steps}, Image guidance: {image_guidance_scale}, "
          f"Text guidance: {guidance_scale}")

    start_time = time.time()

    result = pipeline(
        instruction,
        image=image,
        num_inference_steps=num_inference_steps,
        image_guidance_scale=image_guidance_scale,
        guidance_scale=guidance_scale,
        num_images_per_prompt=num_images,
        generator=generator,
    )

    elapsed = time.time() - start_time
    print(f"   Generated {len(result.images)} image(s) in {elapsed:.1f}s")

    return result.images


def batch_edit(
    pipeline: StableDiffusionInstructPix2PixPipeline,
    image_paths: list,
    instructions: list,
    output_dir: str,
    **kwargs,
):
    """
    Edit multiple images with corresponding instructions.
    
    Args:
        pipeline: Loaded pipeline
        image_paths: List of source image paths
        instructions: List of edit instructions
        output_dir: Directory to save edited images
        **kwargs: Additional arguments passed to edit_image
    """
    ensure_dir(output_dir)

    assert len(image_paths) == len(instructions), \
        "Number of images and instructions must match"

    for i, (img_path, instruction) in enumerate(zip(image_paths, instructions)):
        print(f"\n[{i+1}/{len(image_paths)}] Processing: {img_path}")
        
        image = Image.open(img_path).convert("RGB")
        edited_images = edit_image(pipeline, image, instruction, **kwargs)

        for j, edited in enumerate(edited_images):
            basename = os.path.splitext(os.path.basename(img_path))[0]
            save_path = os.path.join(output_dir, f"{basename}_edited_{j}.png")
            edited.save(save_path)
            print(f"   Saved: {save_path}")


def interactive_mode(pipeline: StableDiffusionInstructPix2PixPipeline):
    """Interactive editing session in the terminal."""
    print("\n" + "="*60)
    print("🖼️  Interactive Image Editing Mode")
    print("="*60)
    print("Commands:")
    print("  edit <image_path> - Load an image")
    print("  quit - Exit")
    print("="*60)

    current_image = None
    current_path = None

    while True:
        try:
            cmd = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 👋")
            break

        if cmd.lower() in ("quit", "exit", "q"):
            print("Goodbye! 👋")
            break
        elif cmd.lower().startswith("edit "):
            path = cmd[5:].strip()
            if os.path.exists(path):
                current_image = Image.open(path).convert("RGB")
                current_path = path
                print(f"Loaded: {path} ({current_image.size})")
            else:
                print(f"File not found: {path}")
        elif current_image is not None and cmd:
            # Treat as instruction
            edited_images = edit_image(pipeline, current_image, cmd)
            save_path = current_path.replace(".", "_edited.", 1)
            edited_images[0].save(save_path)
            print(f"Saved edited image: {save_path}")
            
            # Update current image for chained edits
            current_image = edited_images[0]
        else:
            print("Please load an image first with: edit <image_path>")


def main():
    parser = argparse.ArgumentParser(description="Edit images with text instructions")
    parser.add_argument(
        "--model_path", type=str,
        default="timbrooks/instruct-pix2pix",
        help="Path to fine-tuned model or HuggingFace model ID",
    )
    parser.add_argument("--image", type=str, help="Source image path")
    parser.add_argument("--instruction", type=str, help="Edit instruction")
    parser.add_argument("--output", type=str, default="edited_output.png", help="Output path")
    parser.add_argument("--steps", type=int, default=20, help="Inference steps")
    parser.add_argument("--image_guidance", type=float, default=1.5)
    parser.add_argument("--text_guidance", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_images", type=int, default=1)
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    # Determine device
    device = torch.device(args.device) if args.device else get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    pipeline = load_pipeline(args.model_path, device=device, torch_dtype=dtype)

    if args.interactive:
        interactive_mode(pipeline)
    elif args.image and args.instruction:
        image = Image.open(args.image).convert("RGB")
        edited_images = edit_image(
            pipeline, image, args.instruction,
            num_inference_steps=args.steps,
            image_guidance_scale=args.image_guidance,
            guidance_scale=args.text_guidance,
            num_images=args.num_images,
            seed=args.seed,
        )
        ensure_dir(os.path.dirname(args.output) or ".")
        for i, img in enumerate(edited_images):
            if len(edited_images) > 1:
                path = args.output.replace(".", f"_{i}.", 1)
            else:
                path = args.output
            img.save(path)
            print(f"✅ Saved: {path}")
    else:
        parser.print_help()
        print("\nExample:")
        print('  python -m src.inference --image photo.jpg --instruction "Make it snowy"')


if __name__ == "__main__":
    main()
