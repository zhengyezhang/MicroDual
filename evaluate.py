"""Sliding-window inference and pooled overlap metrics on complete fields."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import normalize, to_tensor

from analysis.metrics import scores
from data import Inputs
from models import load_checkpoint


def positions(n, size, stride):
    return sorted(set(range(0, n - size + 1, stride)) | {n - size})


@torch.no_grad()
def predict(model, image, method, k, device, dataset=None):
    """Return class probabilities on the input grid for an RGB (H, W, 3) array."""
    model.eval()
    h, w = image.shape[:2]
    if method == "camt" and dataset == "metaldam":
        small = Image.fromarray(image).resize((w // 2, h // 2), Image.Resampling.BILINEAR)
        p = predict(model, np.array(small), method, k, device)
        return F.interpolate(
            torch.from_numpy(p)[None], (h, w), mode="bilinear", align_corners=False
        )[0].numpy()

    size = 320 if method == "camt" else 392
    stride = size * 3 // 4
    if min(h, w) < size:
        image = np.pad(
            image, ((0, max(0, size - h)), (0, max(0, size - w)), (0, 0)), mode="reflect"
        )
    x = to_tensor(image)
    if method == "camt":
        x = x.flip(0)
    else:
        x = normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    height, width = x.shape[-2:]
    sums = np.zeros((k, height, width), np.float32)
    count = np.zeros((height, width), np.float32)
    for y in positions(height, size, stride):
        for left in positions(width, size, stride):
            ys, xs = slice(y, y + size), slice(left, left + size)
            window = x[:, ys, xs].unsqueeze(0).to(device)
            sums[:, ys, xs] += model(window).softmax(1)[0].cpu().numpy()
            count[ys, xs] += 1
    return (sums / count[None])[:, :h, :w]


def evaluate(model, inputs, role, device, out=None):
    k = len(inputs.manifest["classes"])
    cm = np.zeros((k, k), np.int64)
    rows = []
    if out is not None:
        out = Path(out)
        (out / "predictions").mkdir(parents=True, exist_ok=False)
    for iid in inputs.manifest["splits"][role]:
        image, y = inputs.field(iid)
        prob = predict(model, image, inputs.method, k, device, inputs.name)
        pred = prob.argmax(0).astype(np.uint8)
        valid = y != 255
        pairs = k * y[valid].astype(int) + pred[valid]
        mat = np.bincount(pairs, minlength=k * k).reshape(k, k)
        cm += mat
        rows.append({"id": iid, **scores(mat)})
        if out is not None:
            Image.fromarray(pred).save(out / "predictions" / f"{iid}.png")
    if not rows:
        raise ValueError(f"No fields in the {role} split")
    result = {"role": role, **scores(cm), "images": rows}
    if out is not None:
        (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--role", choices=["val", "test"], default="test")
    p.add_argument("--device", default="cpu", help="PyTorch device")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    model, config = load_checkpoint(args.checkpoint, args.device)
    inputs = Inputs(args.split, config["method"], args.data_root)
    if inputs.name != config["dataset"] or inputs.manifest["classes"] != config["classes"]:
        p.error("The checkpoint and split must describe the same dataset and ordered classes")
    result = evaluate(model, inputs, args.role, args.device, args.out)
    print(f"{args.role} mIoU = {result['mIoU']:.6f}")


if __name__ == "__main__":
    main()
