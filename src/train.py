"""
Training Script for InstructPix2Pix on MagicBrush
=================================================
Fine-tunes the InstructPix2Pix model on the MagicBrush dataset
for instruction-based image editing.

Usage:
    python -m src.train --config config/train_config.yaml
    
    # With accelerate (recommended for multi-GPU):
    accelerate launch src/train.py --config config/train_config.yaml
"""

import argparse
import logging
import math
import os
import sys
from pathlib import Path

# Ensure project root is on the path (needed for accelerate launch)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionInstructPix2PixPipeline,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from src.dataset import MagicBrushDataset, MagicBrushCollator
from src.utils import load_config, ensure_dir, count_parameters, format_params, log_gpu_memory

logger = get_logger(__name__, log_level="INFO")


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune InstructPix2Pix on MagicBrush")
    parser.add_argument(
        "--config",
        type=str,
        default="config/train_config.yaml",
        help="Path to training config YAML",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    
    model_cfg = config["model"]
    data_cfg = config["dataset"]
    train_cfg = config["training"]
    log_cfg = config["logging"]
    hw_cfg = config["hardware"]

    # ─── Setup Accelerator ───────────────────────────────────────
    project_config = ProjectConfiguration(
        project_dir=train_cfg["output_dir"],
        logging_dir=log_cfg["logging_dir"],
    )

    accelerator = Accelerator(
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        mixed_precision=train_cfg["mixed_precision"],
        log_with=log_cfg["report_to"],
        project_config=project_config,
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if train_cfg.get("seed"):
        set_seed(train_cfg["seed"])

    ensure_dir(train_cfg["output_dir"])

    # ─── Load Pretrained Models ──────────────────────────────────
    pretrained_model = model_cfg["pretrained_model"]
    logger.info(f"Loading pretrained model: {pretrained_model}")

    noise_scheduler = DDPMScheduler.from_pretrained(
        pretrained_model, subfolder="scheduler"
    )
    tokenizer = CLIPTokenizer.from_pretrained(
        pretrained_model, subfolder="tokenizer"
    )
    text_encoder = CLIPTextModel.from_pretrained(
        pretrained_model, subfolder="text_encoder"
    )
    vae = AutoencoderKL.from_pretrained(
        pretrained_model, subfolder="vae"
    )
    unet = UNet2DConditionModel.from_pretrained(
        pretrained_model, subfolder="unet"
    )

    # Freeze VAE and text encoder
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # Gradient checkpointing
    if train_cfg["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()

    # xFormers memory efficient attention
    if hw_cfg.get("enable_xformers"):
        try:
            unet.enable_xformers_memory_efficient_attention()
            logger.info("xFormers memory efficient attention enabled")
        except Exception as e:
            logger.warning(f"xFormers not available: {e}")

    # EMA
    ema_unet = None
    if model_cfg.get("use_ema"):
        ema_unet = EMAModel(unet.parameters())
        logger.info("EMA enabled")

    # Log parameter counts
    total, trainable = count_parameters(unet)
    logger.info(f"UNet parameters: {format_params(total)} total, {format_params(trainable)} trainable")

    # ─── Optimizer ───────────────────────────────────────────────
    if train_cfg.get("use_8bit_adam"):
        try:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
            logger.info("Using 8-bit Adam optimizer")
        except ImportError:
            logger.warning("bitsandbytes not found, using standard AdamW")
            optimizer_cls = torch.optim.AdamW
    else:
        optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        unet.parameters(),
        lr=train_cfg["learning_rate"],
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )

    # ─── Dataset & DataLoader ────────────────────────────────────
    train_dataset = MagicBrushDataset(
        split="train",
        resolution=data_cfg["resolution"],
        center_crop=data_cfg.get("center_crop", True),
        random_flip=data_cfg.get("random_flip", False),
        cache_dir=data_cfg.get("cache_dir"),
        tokenizer=tokenizer,
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=train_cfg["train_batch_size"],
        shuffle=True,
        collate_fn=MagicBrushCollator(tokenizer=tokenizer),
        num_workers=hw_cfg.get("dataloader_num_workers", 4),
        pin_memory=True,
        drop_last=True,
    )

    # ─── Learning Rate Scheduler ─────────────────────────────────
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / train_cfg["gradient_accumulation_steps"]
    )

    max_train_steps = train_cfg.get("max_train_steps")
    if max_train_steps is None:
        max_train_steps = train_cfg["num_train_epochs"] * num_update_steps_per_epoch

    lr_scheduler = get_scheduler(
        train_cfg["lr_scheduler"],
        optimizer=optimizer,
        num_warmup_steps=train_cfg["lr_warmup_steps"] * accelerator.num_processes,
        num_training_steps=max_train_steps * accelerator.num_processes,
    )

    # ─── Prepare with Accelerator ────────────────────────────────
    unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, train_dataloader, lr_scheduler
    )

    if hw_cfg.get("allow_tf32") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    # Move frozen models to device
    weight_dtype = torch.float16 if train_cfg["mixed_precision"] == "fp16" else torch.float32
    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    if ema_unet is not None:
        ema_unet.to(accelerator.device)

    # ─── Training Loop ───────────────────────────────────────────
    num_epochs = math.ceil(max_train_steps / num_update_steps_per_epoch)
    total_batch_size = (
        train_cfg["train_batch_size"]
        * accelerator.num_processes
        * train_cfg["gradient_accumulation_steps"]
    )

    logger.info("***** Starting Training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {num_epochs}")
    logger.info(f"  Batch size per device = {train_cfg['train_batch_size']}")
    logger.info(f"  Total train batch size = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {train_cfg['gradient_accumulation_steps']}")
    logger.info(f"  Total optimization steps = {max_train_steps}")

    global_step = 0
    first_epoch = 0

    # Resume from checkpoint
    if args.resume_from:
        accelerator.load_state(args.resume_from)
        global_step = int(os.path.basename(args.resume_from).split("-")[-1])
        first_epoch = global_step // num_update_steps_per_epoch

    progress_bar = tqdm(
        range(global_step, max_train_steps),
        disable=not accelerator.is_local_main_process,
        desc="Training",
    )

    for epoch in range(first_epoch, num_epochs):
        unet.train()
        train_loss = 0.0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(unet):
                # ─── Encode images to latent space ───
                original_pixel_values = batch["original_pixel_values"].to(
                    dtype=weight_dtype
                )
                edited_pixel_values = batch["edited_pixel_values"].to(
                    dtype=weight_dtype
                )

                # Encode source and target images
                latents = vae.encode(
                    edited_pixel_values
                ).latent_dist.sample() * vae.config.scaling_factor

                original_image_latents = vae.encode(
                    original_pixel_values
                ).latent_dist.sample() * vae.config.scaling_factor

                # ─── Add noise to target latents ───
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (bsz,), device=latents.device,
                ).long()

                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # ─── Encode text instruction ───
                encoder_hidden_states = text_encoder(
                    batch["input_ids"]
                )[0]

                # ─── Concatenate original image latents with noisy latents ───
                # InstructPix2Pix concatenates the source image latents 
                # with the noisy target latents as input to the UNet
                concatenated_noisy_latents = torch.cat(
                    [noisy_latents, original_image_latents], dim=1
                )

                # ─── Predict noise ───
                model_pred = unet(
                    concatenated_noisy_latents,
                    timesteps,
                    encoder_hidden_states,
                ).sample

                # ─── Compute loss ───
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")

                avg_loss = accelerator.gather(loss.repeat(train_cfg["train_batch_size"])).mean()
                train_loss += avg_loss.item() / train_cfg["gradient_accumulation_steps"]

                # ─── Backward pass ───
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), train_cfg["max_grad_norm"])

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # ─── Post-step updates ───
            if accelerator.sync_gradients:
                if ema_unet is not None:
                    ema_unet.step(unet.parameters())

                progress_bar.update(1)
                global_step += 1

                # Log metrics
                accelerator.log(
                    {"train_loss": train_loss, "lr": lr_scheduler.get_last_lr()[0]},
                    step=global_step,
                )
                train_loss = 0.0

                # Save checkpoint
                if global_step % train_cfg["checkpointing_steps"] == 0:
                    if accelerator.is_main_process:
                        save_path = os.path.join(
                            train_cfg["output_dir"], f"checkpoint-{global_step}"
                        )
                        accelerator.save_state(save_path)
                        logger.info(f"Saved checkpoint at step {global_step}")

            if global_step >= max_train_steps:
                break

        # ─── End of Epoch Validation ─────────────────────────────
        if accelerator.is_main_process and (
            epoch % train_cfg.get("validation_epochs", 5) == 0
        ):
            logger.info(f"Epoch {epoch} completed. Running validation...")
            _run_validation(
                accelerator=accelerator,
                unet=unet,
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                noise_scheduler=noise_scheduler,
                ema_unet=ema_unet,
                config=config,
                epoch=epoch,
                weight_dtype=weight_dtype,
            )

    # ─── Save Final Model ────────────────────────────────────────
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unet_unwrapped = accelerator.unwrap_model(unet)

        if ema_unet is not None:
            ema_unet.copy_to(unet_unwrapped.parameters())

        pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            pretrained_model,
            unet=unet_unwrapped,
            text_encoder=text_encoder,
            vae=vae,
            tokenizer=tokenizer,
        )
        pipeline.save_pretrained(train_cfg["output_dir"])
        logger.info(f"Model saved to {train_cfg['output_dir']}")

    accelerator.end_training()
    logger.info("Training completed! 🎉")


def _run_validation(
    accelerator,
    unet,
    vae,
    text_encoder,
    tokenizer,
    noise_scheduler,
    ema_unet,
    config,
    epoch,
    weight_dtype,
):
    """Run validation and save sample images."""
    from src.dataset import MagicBrushDataset
    from src.utils import save_images_grid, tensor_to_pil

    logger.info("Running validation...")

    # Load validation samples
    val_dataset = MagicBrushDataset(
        split="dev",
        resolution=config["dataset"]["resolution"],
        max_samples=config["training"].get("num_validation_images", 4),
        tokenizer=tokenizer,
    )

    # Create pipeline for inference
    unet_unwrapped = accelerator.unwrap_model(unet)

    if ema_unet is not None:
        ema_unet.store(unet_unwrapped.parameters())
        ema_unet.copy_to(unet_unwrapped.parameters())

    pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        config["model"]["pretrained_model"],
        unet=unet_unwrapped,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        safety_checker=None,
        torch_dtype=weight_dtype,
    )
    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    inf_cfg = config["inference"]
    images_for_grid = []
    titles_for_grid = []

    for i in range(len(val_dataset)):
        sample = val_dataset[i]
        source_pil = tensor_to_pil(sample["original_pixel_values"])
        target_pil = tensor_to_pil(sample["edited_pixel_values"])
        instruction = sample["instruction"]

        with torch.autocast("cuda"):
            edited = pipeline(
                instruction,
                image=source_pil,
                num_inference_steps=inf_cfg["num_inference_steps"],
                image_guidance_scale=inf_cfg["image_guidance_scale"],
                guidance_scale=inf_cfg["guidance_scale"],
            ).images[0]

        images_for_grid.extend([source_pil, edited, target_pil])
        titles_for_grid.extend([
            "Source",
            f"Edited: {instruction[:40]}...",
            "Ground Truth",
        ])

    # Save validation grid
    save_path = os.path.join(
        config["training"]["output_dir"],
        f"validation/epoch_{epoch}.png",
    )
    save_images_grid(images_for_grid, titles_for_grid, save_path, nrow=3)

    if ema_unet is not None:
        ema_unet.restore(unet_unwrapped.parameters())

    del pipeline
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
