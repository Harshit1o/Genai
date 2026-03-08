"""
Evaluation Script for Instruction-Based Image Editing
=====================================================
Computes various metrics to evaluate the quality of edited images
against ground truth target images.

Metrics:
    - CLIP Score (text-image alignment)
    - SSIM (Structural Similarity)
    - PSNR (Peak Signal-to-Noise Ratio)
    - LPIPS (Learned Perceptual Image Patch Similarity)
    - L1 / L2 Distance
    - CLIP Direction Score (measures edit direction consistency)

Usage:
    python -m src.evaluate \
        --model_path ./outputs/magicbrush-instruct-pix2pix \
        --split dev \
        --num_samples 50
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.utils import ensure_dir, get_device, tensor_to_pil


@dataclass
class EvalMetrics:
    """Container for evaluation metrics."""
    clip_score: float = 0.0
    ssim: float = 0.0
    psnr: float = 0.0
    lpips: float = 0.0
    l1_distance: float = 0.0
    l2_distance: float = 0.0
    clip_direction_score: float = 0.0
    num_samples: int = 0

    def to_dict(self) -> dict:
        return {
            "clip_score": round(self.clip_score, 4),
            "ssim": round(self.ssim, 4),
            "psnr": round(self.psnr, 2),
            "lpips": round(self.lpips, 4),
            "l1_distance": round(self.l1_distance, 4),
            "l2_distance": round(self.l2_distance, 4),
            "clip_direction_score": round(self.clip_direction_score, 4),
            "num_samples": self.num_samples,
        }

    def __str__(self) -> str:
        lines = [
            "=" * 50,
            "📊 Evaluation Results",
            "=" * 50,
            f"  CLIP Score (↑):           {self.clip_score:.4f}",
            f"  SSIM (↑):                 {self.ssim:.4f}",
            f"  PSNR (↑):                 {self.psnr:.2f} dB",
            f"  LPIPS (↓):                {self.lpips:.4f}",
            f"  L1 Distance (↓):          {self.l1_distance:.4f}",
            f"  L2 Distance (↓):          {self.l2_distance:.4f}",
            f"  CLIP Direction (↑):       {self.clip_direction_score:.4f}",
            f"  Number of Samples:        {self.num_samples}",
            "=" * 50,
        ]
        return "\n".join(lines)


class ImageEditEvaluator:
    """
    Evaluator for instruction-based image editing models.
    
    Computes multiple metrics comparing edited images to ground truth targets.
    """

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or get_device()
        self._clip_model = None
        self._clip_processor = None
        self._lpips_model = None

    def _load_clip(self):
        """Lazy load CLIP model."""
        if self._clip_model is None:
            import open_clip
            self._clip_model, _, self._clip_processor = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="openai"
            )
            self._clip_model = self._clip_model.to(self.device).eval()
            self._clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
            print("CLIP model loaded")

    def _load_lpips(self):
        """Lazy load LPIPS model."""
        if self._lpips_model is None:
            import lpips
            self._lpips_model = lpips.LPIPS(net="alex").to(self.device).eval()
            print("LPIPS model loaded")

    @torch.no_grad()
    def compute_clip_score(
        self, image: Image.Image, text: str
    ) -> float:
        """Compute CLIP similarity between image and text."""
        self._load_clip()

        image_input = self._clip_processor(image).unsqueeze(0).to(self.device)
        text_input = self._clip_tokenizer([text]).to(self.device)

        image_features = self._clip_model.encode_image(image_input)
        text_features = self._clip_model.encode_text(text_input)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        similarity = (image_features @ text_features.T).item()
        return similarity

    @torch.no_grad()
    def compute_clip_direction_score(
        self,
        source_image: Image.Image,
        edited_image: Image.Image,
        instruction: str,
    ) -> float:
        """
        Compute CLIP direction score.
        Measures if the edit direction in image space aligns with
        the text instruction direction.
        """
        self._load_clip()

        source_input = self._clip_processor(source_image).unsqueeze(0).to(self.device)
        edited_input = self._clip_processor(edited_image).unsqueeze(0).to(self.device)

        source_features = self._clip_model.encode_image(source_input)
        edited_features = self._clip_model.encode_image(edited_input)

        # Compute image direction
        image_direction = edited_features - source_features
        image_direction = image_direction / image_direction.norm(dim=-1, keepdim=True)

        # Compute text direction (instruction encoding)
        text_input = self._clip_tokenizer([instruction]).to(self.device)
        text_features = self._clip_model.encode_text(text_input)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Cosine similarity between directions
        direction_score = (image_direction @ text_features.T).item()
        return direction_score

    def compute_ssim(
        self, pred: Image.Image, target: Image.Image
    ) -> float:
        """Compute SSIM between predicted and target images."""
        from torchmetrics.image import StructuralSimilarityIndexMeasure

        pred_tensor = self._pil_to_tensor(pred).unsqueeze(0).to(self.device)
        target_tensor = self._pil_to_tensor(target).unsqueeze(0).to(self.device)

        ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        return ssim(pred_tensor, target_tensor).item()

    def compute_psnr(
        self, pred: Image.Image, target: Image.Image
    ) -> float:
        """Compute PSNR between predicted and target images."""
        from torchmetrics.image import PeakSignalNoiseRatio

        pred_tensor = self._pil_to_tensor(pred).unsqueeze(0).to(self.device)
        target_tensor = self._pil_to_tensor(target).unsqueeze(0).to(self.device)

        psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        return psnr(pred_tensor, target_tensor).item()

    @torch.no_grad()
    def compute_lpips(
        self, pred: Image.Image, target: Image.Image
    ) -> float:
        """Compute LPIPS perceptual distance."""
        self._load_lpips()

        # LPIPS expects tensors in [-1, 1]
        pred_tensor = self._pil_to_tensor(pred, normalize=True).unsqueeze(0).to(self.device)
        target_tensor = self._pil_to_tensor(target, normalize=True).unsqueeze(0).to(self.device)

        return self._lpips_model(pred_tensor, target_tensor).item()

    def compute_l1_l2(
        self, pred: Image.Image, target: Image.Image
    ) -> tuple:
        """Compute L1 and L2 distances."""
        pred_arr = np.array(pred).astype(np.float32) / 255.0
        target_arr = np.array(target).astype(np.float32) / 255.0

        l1 = np.mean(np.abs(pred_arr - target_arr))
        l2 = np.sqrt(np.mean((pred_arr - target_arr) ** 2))

        return l1, l2

    def _pil_to_tensor(
        self, image: Image.Image, normalize: bool = False
    ) -> torch.Tensor:
        """Convert PIL to tensor [0, 1] or [-1, 1]."""
        import torchvision.transforms as T
        
        if normalize:
            transform = T.Compose([T.ToTensor(), T.Normalize([0.5], [0.5])])
        else:
            transform = T.ToTensor()
        return transform(image.convert("RGB"))

    def evaluate_single(
        self,
        source_image: Image.Image,
        edited_image: Image.Image,
        target_image: Image.Image,
        instruction: str,
    ) -> Dict[str, float]:
        """
        Evaluate a single edited image against ground truth.
        
        Args:
            source_image: Original source image
            edited_image: Model's edited output
            target_image: Ground truth target
            instruction: Edit instruction text
            
        Returns:
            Dictionary of metric values
        """
        # Resize all images to same size for consistent comparison
        size = (256, 256)
        edited_image = edited_image.resize(size, Image.LANCZOS)
        target_image = target_image.resize(size, Image.LANCZOS)
        source_image = source_image.resize(size, Image.LANCZOS)

        clip_score = self.compute_clip_score(edited_image, instruction)
        clip_dir = self.compute_clip_direction_score(source_image, edited_image, instruction)
        ssim = self.compute_ssim(edited_image, target_image)
        psnr = self.compute_psnr(edited_image, target_image)
        lpips_val = self.compute_lpips(edited_image, target_image)
        l1, l2 = self.compute_l1_l2(edited_image, target_image)

        return {
            "clip_score": clip_score,
            "clip_direction_score": clip_dir,
            "ssim": ssim,
            "psnr": psnr,
            "lpips": lpips_val,
            "l1_distance": l1,
            "l2_distance": l2,
        }

    def evaluate_dataset(
        self,
        model_path: str,
        split: str = "dev",
        num_samples: Optional[int] = None,
        output_dir: str = "./outputs/evaluation",
    ) -> EvalMetrics:
        """
        Evaluate model on MagicBrush dataset split.
        
        Args:
            model_path: Path to fine-tuned model
            split: Dataset split to evaluate on
            num_samples: Max samples to evaluate
            output_dir: Directory to save results
            
        Returns:
            EvalMetrics with aggregated results
        """
        from src.dataset import MagicBrushDataset
        from src.inference import load_pipeline, edit_image

        ensure_dir(output_dir)

        # Load model
        pipeline = load_pipeline(model_path, device=self.device)

        # Load dataset  
        dataset = MagicBrushDataset(
            split=split,
            resolution=256,
            max_samples=num_samples,
        )

        # Collect all metrics
        all_metrics = {
            "clip_score": [],
            "clip_direction_score": [],
            "ssim": [],
            "psnr": [],
            "lpips": [],
            "l1_distance": [],
            "l2_distance": [],
        }

        per_sample_results = []

        for i in tqdm(range(len(dataset)), desc="Evaluating"):
            sample = dataset[i]
            source_pil = tensor_to_pil(sample["original_pixel_values"])
            target_pil = tensor_to_pil(sample["edited_pixel_values"])
            instruction = sample["instruction"]

            # Generate edited image
            edited_images = edit_image(
                pipeline, source_pil, instruction,
                num_inference_steps=20,
                seed=42,
            )
            edited_pil = edited_images[0]

            # Compute metrics
            metrics = self.evaluate_single(
                source_pil, edited_pil, target_pil, instruction
            )

            for key in all_metrics:
                all_metrics[key].append(metrics[key])

            per_sample_results.append({
                "index": i,
                "instruction": instruction,
                **metrics,
            })

            # Save comparison every 10 samples
            if i % 10 == 0:
                from src.utils import save_images_grid
                save_images_grid(
                    [source_pil, edited_pil, target_pil],
                    ["Source", f"Edited", "Ground Truth"],
                    os.path.join(output_dir, f"comparison_{i}.png"),
                    nrow=3,
                )

        # Aggregate metrics
        results = EvalMetrics(
            clip_score=np.mean(all_metrics["clip_score"]),
            ssim=np.mean(all_metrics["ssim"]),
            psnr=np.mean(all_metrics["psnr"]),
            lpips=np.mean(all_metrics["lpips"]),
            l1_distance=np.mean(all_metrics["l1_distance"]),
            l2_distance=np.mean(all_metrics["l2_distance"]),
            clip_direction_score=np.mean(all_metrics["clip_direction_score"]),
            num_samples=len(dataset),
        )

        # Save results
        results_path = os.path.join(output_dir, "eval_results.json")
        with open(results_path, "w") as f:
            json.dump({
                "aggregated": results.to_dict(),
                "per_sample": per_sample_results,
            }, f, indent=2)

        print(results)
        print(f"\nDetailed results saved to: {results_path}")

        return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate image editing model")
    parser.add_argument(
        "--model_path", type=str,
        default="timbrooks/instruct-pix2pix",
        help="Model path or HuggingFace model ID",
    )
    parser.add_argument("--split", type=str, default="dev")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="./outputs/evaluation")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else get_device()
    evaluator = ImageEditEvaluator(device=device)

    results = evaluator.evaluate_dataset(
        model_path=args.model_path,
        split=args.split,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
    )

    print(results)


if __name__ == "__main__":
    main()
