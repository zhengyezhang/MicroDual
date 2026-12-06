"""Measure teacher coverage and sensitivity to changes in image appearance."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

from analysis.common import write_csv
from analysis.metrics import ratio
from data import Inputs
from evaluate import predict
from models import load_checkpoint

CONDITIONS = ("clean", "noise_001", "noise_003", "blur_08", "contrast_075", "contrast_125")


def perturb(image, condition, dataset, image_id):
    """Return one RGB uint8 image and reproducibility metadata."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB uint8 analysis-grid image")
    if condition not in CONDITIONS:
        raise ValueError(condition)
    x = image.astype(np.float32) / 255.0
    seed = int.from_bytes(
        hashlib.sha256(f"appearance_v1|{dataset}|{image_id}".encode()).digest()[:8], "big"
    )
    if condition.startswith("noise_"):
        sigma = {"noise_001": 0.01, "noise_003": 0.03}[condition]
        # The same noise field is shared across RGB channels and both severities.
        noise = np.random.Generator(np.random.PCG64(seed)).standard_normal(
            (*image.shape[:2], 1), dtype=np.float32
        )
        changed = x + sigma * noise
    elif condition == "blur_08":
        changed = gaussian_filter(x, sigma=(0.8, 0.8, 0), mode="reflect", truncate=4.0)
    elif condition.startswith("contrast_"):
        alpha = {"contrast_075": 0.75, "contrast_125": 1.25}[condition]
        center = x.mean(axis=(0, 1), keepdims=True)
        changed = center + alpha * (x - center)
    else:
        changed = x
    clipped_fraction = float(np.mean((changed < 0) | (changed > 1)))
    output = np.rint(np.clip(changed, 0, 1) * 255).astype(np.uint8)
    metadata = dict(
        dataset=dataset,
        id=image_id,
        condition=condition,
        noise_seed=seed if condition.startswith("noise_") else None,
        clipped_channel_fraction=clipped_fraction,
        rms_change_unit_intensity=float(
            np.sqrt(np.mean((output.astype(np.float32) / 255 - x) ** 2))
        ),
        input_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
        output_sha256=hashlib.sha256(output.tobytes()).hexdigest(),
        domain="existing analysis grid; transforms precede normalization and tiling",
    )
    return output, metadata


def central_field(image, mask, size=392):
    """Centred native-pixel crop; reflect image only and ignore every padded mask pixel."""
    assert image.shape[:2] == mask.shape
    h, w = mask.shape
    py, px = max(size - h, 0), max(size - w, 0)
    top, left = py // 2, px // 2
    if py or px:
        image = np.pad(image, ((top, py - top), (left, px - left), (0, 0)), mode="reflect")
        mask = np.pad(mask, ((top, py - top), (left, px - left)), constant_values=255)
    y0, x0 = (image.shape[0] - size) // 2, (image.shape[1] - size) // 2
    return (
        image[y0 : y0 + size, x0 : x0 + size].copy(),
        mask[y0 : y0 + size, x0 : x0 + size].copy(),
        dict(
            original_height=h,
            original_width=w,
            crop_origin_y=y0 - top,
            crop_origin_x=x0 - left,
            padded_top=top,
            padded_bottom=py - top,
            padded_left=left,
            padded_right=px - left,
        ),
    )


def semantic_edge(y, valid=None):
    valid = np.ones(y.shape, bool) if valid is None else valid
    edge = np.zeros(y.shape, bool)
    change = (y[1:] != y[:-1]) & valid[1:] & valid[:-1]
    edge[1:] |= change
    edge[:-1] |= change
    change = (y[:, 1:] != y[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    edge[:, 1:] |= change
    edge[:, :-1] |= change
    return edge


def teacher_counts(truth, pred, confidence, classes):
    valid = truth != 255
    band = maximum_filter(semantic_edge(truth, valid), size=5, mode="constant")
    accepted = confidence >= 0.95
    for idx, name in [(-1, "all_classes")] + list(enumerate(classes)):
        pixels = valid if idx == -1 else valid & (truth == idx)
        for label, region in [
            ("all", pixels),
            ("boundary_band", pixels & band),
            ("interior", pixels & ~band),
        ]:
            selected = accepted & region
            correct = selected & (truth == pred)
            yield (idx, name, label), (region.sum(), selected.sum(), correct.sum())


def summarize(key, counts):
    idx, name, label = key
    total, accepted, correct = map(int, counts)
    return dict(
        class_id=idx,
        class_name=name,
        region=label,
        total=total,
        accepted=accepted,
        correct=correct,
        coverage=ratio(accepted, total),
        accepted_accuracy=ratio(correct, accepted),
        correct_support=ratio(correct, total),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", required=True, choices=["teacher", "appearance"])
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--split", type=Path, required=True)
    cli.add_argument("--data-root", type=Path, default=Path("data"))
    cli.add_argument("--device", default="cpu", help="PyTorch device")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    model, config = load_checkpoint(args.checkpoint, args.device)
    method = config["method"]
    if args.mode == "teacher" and method not in ("microdual", "supervised_ema"):
        cli.error("Teacher analysis requires an EMA checkpoint")
    data = Inputs(args.split, method, args.data_root)
    classes = data.manifest["classes"]
    if data.name != config["dataset"] or classes != config["classes"]:
        cli.error("Checkpoint and split must use the same dataset and ordered classes")
    args.out.mkdir(parents=True)
    pooled = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    fields = []
    for iid in data.manifest["splits"]["test"]:
        image, ref = data.field(iid)
        if args.mode == "appearance":
            for condition in CONDITIONS:
                x, metadata = perturb(image, condition, data.name, iid)
                q = predict(model, x, method, len(classes), args.device, data.name)
                dest = args.out / condition
                dest.mkdir(exist_ok=True)
                Image.fromarray(q.argmax(0).astype(np.uint8)).save(dest / f"{iid}.png")
                fields.append(metadata)
        else:
            x, truth, crop = central_field(image, ref)
            q = predict(model, x, method, len(classes), args.device, data.name)
            pred, confidence = q.argmax(0).astype(np.uint8), q.max(0)
            np.savez_compressed(args.out / f"{iid}.npz", pred=pred, confidence=confidence)
            for key, counts in teacher_counts(truth, pred, confidence, classes):
                pooled[key] += counts
                fields.append(dict(id=iid, **crop, **summarize(key, counts)))
    write_csv(args.out / "fields.csv", fields)
    if pooled:
        write_csv(args.out / "coverage.csv", [summarize(k, v) for k, v in pooled.items()])


if __name__ == "__main__":
    main()
