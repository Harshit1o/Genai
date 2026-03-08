"""
Web Demo Server
===============
Flask API server for the instruction-based image editing web demo.

Usage:
    python app/server.py --model_path timbrooks/instruct-pix2pix
    python app/server.py --model_path ./outputs/magicbrush-instruct-pix2pix --port 5000
"""

import argparse
import base64
import io
import os
import sys
import time

# MPS (Apple Silicon) fallback — must be set BEFORE torch is imported
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)

# Global pipeline reference
pipeline = None


def init_model(model_path: str):
    """Initialize the model pipeline."""
    global pipeline
    from src.inference import load_pipeline
    from src.utils import get_device

    device = get_device()
    import torch
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipeline = load_pipeline(model_path, device=device, torch_dtype=dtype)


@app.route("/")
def index():
    """Serve the web UI."""
    return send_from_directory(".", "index.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "model_loaded": pipeline is not None,
    })


@app.route("/api/edit", methods=["POST"])
def edit_image():
    """
    Edit an image based on text instruction.
    
    Expects multipart/form-data with:
        - image: Source image file
        - instruction: Edit instruction text
        - steps (optional): Number of inference steps
        - image_guidance (optional): Image guidance scale
        - text_guidance (optional): Text guidance scale
        - seed (optional): Random seed
    """
    if pipeline is None:
        return jsonify({"error": "Model not loaded"}), 503

    # Parse request
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    image_file = request.files["image"]
    instruction = request.form.get("instruction", "")

    if not instruction.strip():
        return jsonify({"error": "No instruction provided"}), 400

    # Parse optional parameters
    steps = int(request.form.get("steps", 20))
    image_guidance = float(request.form.get("image_guidance", 1.5))
    text_guidance = float(request.form.get("text_guidance", 7.0))
    seed = request.form.get("seed")
    seed = int(seed) if seed else None

    try:
        # Load source image
        source_image = Image.open(image_file.stream).convert("RGB")

        # Edit image
        from src.inference import edit_image as run_edit

        start_time = time.time()
        edited_images = run_edit(
            pipeline,
            source_image,
            instruction,
            num_inference_steps=steps,
            image_guidance_scale=image_guidance,
            guidance_scale=text_guidance,
            seed=seed,
        )
        elapsed = time.time() - start_time

        # Convert edited image to base64
        edited_image = edited_images[0]
        buffer = io.BytesIO()
        edited_image.save(buffer, format="PNG")
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return jsonify({
            "edited_image": f"data:image/png;base64,{image_base64}",
            "instruction": instruction,
            "time_seconds": round(elapsed, 2),
            "parameters": {
                "steps": steps,
                "image_guidance": image_guidance,
                "text_guidance": text_guidance,
                "seed": seed,
            },
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/batch_edit", methods=["POST"])
def batch_edit():
    """
    Edit an image with multiple instructions.
    
    Returns multiple edited versions for comparison.
    """
    if pipeline is None:
        return jsonify({"error": "Model not loaded"}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    image_file = request.files["image"]
    instructions_raw = request.form.get("instructions", "")
    instructions = [i.strip() for i in instructions_raw.split("\n") if i.strip()]

    if not instructions:
        return jsonify({"error": "No instructions provided"}), 400

    try:
        source_image = Image.open(image_file.stream).convert("RGB")
        from src.inference import edit_image as run_edit

        results = []
        for instruction in instructions:
            edited_images = run_edit(pipeline, source_image, instruction)
            edited = edited_images[0]

            buffer = io.BytesIO()
            edited.save(buffer, format="PNG")
            buffer.seek(0)
            img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

            results.append({
                "instruction": instruction,
                "edited_image": f"data:image/png;base64,{img_b64}",
            })

        return jsonify({"results": results})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


def main():
    parser = argparse.ArgumentParser(description="Image editing web demo server")
    parser.add_argument(
        "--model_path", type=str,
        default="timbrooks/instruct-pix2pix",
        help="Model path or HuggingFace model ID",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print("🚀 Starting MagicBrush Image Editing Server")
    init_model(args.model_path)
    
    print(f"\n🌐 Server running at http://localhost:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
