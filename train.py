"""Train one segmentation model and test the selected and final checkpoints."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from data import Inputs, SEED, seed
from evaluate import evaluate
from models import DPT_METHODS, METHODS, MICRONET_METHODS, ROOT, build, optimizer_for, update_ema

ABLATIONS = ("none", "no_cutmix", "shared_view", "all_pixels", "student_targets")
UPDATES = 2000


def mix(tensor, box):
    gate = box[:, None] if tensor.ndim == 4 else box
    return torch.where(gate, tensor.flip(0), tensor)


def ssl_loss(model, teacher, batch, ablation="none"):
    """Accumulate gradients for 0.5 * labeled CE + 0.25 * CE per strong view."""
    x, y, weak, s1, s2, b1, b2 = batch
    # Draw both views and boxes before the ablation to keep the random sequence fixed.
    if ablation == "no_cutmix":
        b1, b2 = torch.zeros_like(b1), torch.zeros_like(b2)
    elif ablation == "shared_view":
        s2, b2 = s1, b1

    with torch.no_grad():
        if ablation == "student_targets":
            was_training = model.training
            model.eval()
            try:
                logits = model(weak)
            finally:
                model.train(was_training)
        else:
            logits = teacher(weak)
        confidence, label = logits.softmax(1).max(1)
        accepted = confidence >= 0.95
        if ablation == "all_pixels":
            accepted = torch.ones_like(accepted)

    loss_l = F.cross_entropy(model(x), y, ignore_index=255)
    (0.5 * loss_l).backward()
    views = torch.cat([mix(s1, b1), mix(s2, b2)])
    predictions = model(views, comp_drop=True).chunk(2)
    loss_u = 0
    for prediction, box in zip(predictions, (b1, b2)):
        ce = F.cross_entropy(prediction, mix(label, box), reduction="none")
        # The denominator includes every pixel, including rejected pseudo-labels.
        loss_u = loss_u + (ce * mix(accepted, box)).mean() / 2
    (0.5 * loss_u).backward()
    return {
        "loss": 0.5 * (loss_l.detach() + loss_u.detach()),
        "loss_l": loss_l.detach(),
        "loss_u": loss_u.detach(),
        "accepted_fraction": accepted.float().mean(),
    }


def supervised_loss(logits, y, method):
    ce = F.cross_entropy(logits, y, ignore_index=255)
    if method == "supervised_ema":
        return 0.5 * ce
    if method in MICRONET_METHODS:
        k = logits.shape[1]
        valid = (y != 255)[:, None]
        target = F.one_hot(y.clamp_max(k - 1), k).permute(0, 3, 1, 2).float() * valid
        prob = logits.softmax(1) * valid
        dims = (0, 2, 3)
        dice = (2 * (prob * target).sum(dims) + 1e-6) / (prob.sum(dims) + target.sum(dims) + 1e-6)
        return 0.7 * ce + 0.3 * (1 - dice.mean())
    return ce


def append_row(path, row):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, allow_nan=False) + "\n")


def train(args):
    method, run, device = args.method, args.out, args.device
    inputs = Inputs(args.split, method, args.data_root)
    ssl = method in ("microdual", "camt")
    if not inputs.manifest["labeled"] or (ssl and not inputs.manifest["unlabeled"]):
        raise ValueError("Missing labeled or unlabeled training fields for this method")
    classes = inputs.manifest["classes"]
    seed(SEED)
    camt = teacher = None
    if method == "camt":
        from camt_adapter import CAMT

        camt = CAMT(ROOT / "vendor/camt", len(classes), device=device)
        model = camt.student
    else:
        model = build(method, len(classes), device)
        if method in ("microdual", "supervised_ema"):
            teacher = copy.deepcopy(model).eval().requires_grad_(False)

    inference = teacher if teacher is not None else model
    opt = optimizer_for(model, method)
    lrs = [group["lr"] for group in opt.param_groups]
    config = {
        "dataset": inputs.name,
        "classes": classes,
        "method": method,
        "ablation": args.ablation,
        "seed": SEED,
        "updates": args.steps,
        "batch_l": inputs.batch,
        "batch_u": inputs.batch if ssl else 0,
        "crop": inputs.size,
        "split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
        "initial_lrs": sorted(set(lrs)),
        "validation_every": 100,
        "inference_model": "ema_teacher" if teacher is not None else "student",
    }
    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()):
        raise ValueError("Choose a new or empty --out directory")
    (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    best = -1.0
    for step in range(args.steps):
        data, epoch = inputs.batch_at(step, ssl)
        batch = [x.to(device) for x in data]
        model.train()
        opt.zero_grad(set_to_none=True)
        if method in DPT_METHODS or method == "segformer":
            warmup = min(1, (step + 1) / 20) if method == "segformer" else 1
            for group, lr in zip(opt.param_groups, lrs):
                group["lr"] = lr * (1 - step / UPDATES) ** 0.9 * warmup

        if method == "microdual":
            stat = ssl_loss(model, teacher, batch, args.ablation)
        elif camt is not None:
            stat = camt.loss(*batch, iteration=step, epoch=epoch)
            stat["loss"].backward()
        else:
            loss = supervised_loss(model(batch[0]), batch[1], method)
            loss.backward()
            stat = {"loss": loss.detach()}
        stat = {k: float(v.detach() if torch.is_tensor(v) else v) for k, v in stat.items()}
        if not all(math.isfinite(v) for v in stat.values()):
            raise FloatingPointError(stat)
        opt.step()
        if camt is not None:
            camt.after_optimizer_step()
        elif teacher is not None:
            update_ema(model, teacher, step)

        update = step + 1
        if update <= 3 or update % 10 == 0 or update == args.steps:
            row = {"step": update, "epoch": epoch, **stat}
            append_row(run / "training.jsonl", row)
            print(json.dumps(row), flush=True)
        if update % 100 == 0 or update == args.steps:
            result = evaluate(inference, inputs, "val", device)
            append_row(run / "validation.jsonl", {"step": update, **result})
            score = result["mIoU"]
            checkpoint = {
                "model": inference.state_dict(),
                "step": update,
                "validation_mIoU": score,
                "config": config,
            }
            if score > best:
                best = score
                torch.save(checkpoint, run / "best.pt")
            if update == args.steps:
                torch.save(checkpoint, run / "final.pt")
            print(f"Step {update} validation mIoU = {score:.6f}", flush=True)

    for name in ("final", "best"):
        checkpoint = torch.load(run / f"{name}.pt", map_location="cpu", weights_only=True)
        inference.load_state_dict(checkpoint["model"])
        result = evaluate(inference, inputs, "test", device, run / name)
        print(f"{name} (step {checkpoint['step']}) test mIoU = {result['mIoU']:.6f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--method", choices=METHODS, default="microdual")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu", help="PyTorch device")
    p.add_argument("--ablation", choices=ABLATIONS, default="none")
    p.add_argument(
        "--steps",
        type=int,
        default=UPDATES,
        help="Stop early for a smoke test, keeping the 2000-update learning rate schedule",
    )
    args = p.parse_args()
    if not 1 <= args.steps <= UPDATES:
        p.error(f"--steps must be between 1 and {UPDATES}")
    if args.ablation != "none" and args.method != "microdual":
        p.error("--ablation applies only to MicroDual")
    train(args)


if __name__ == "__main__":
    main()
