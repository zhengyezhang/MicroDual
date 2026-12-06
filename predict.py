"""Predict one complete field and save its class indices as a PNG."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import predict
from models import load_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu", help="PyTorch device")
    args = p.parse_args()
    if args.out.exists() or args.out.suffix.lower() != ".png":
        p.error("--out must name a new PNG file")
    model, config = load_checkpoint(args.checkpoint, args.device)
    image = np.array(Image.open(args.image).convert("RGB"))
    p_map = predict(
        model, image, config["method"], len(config["classes"]), args.device, config["dataset"]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(p_map.argmax(0).astype(np.uint8)).save(args.out)


if __name__ == "__main__":
    main()
