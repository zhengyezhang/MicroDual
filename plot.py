"""Compare class maps and pixel errors on the same test field or enlarged window."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from analysis.common import read


CLASSES = {
    "gamma": (["Background", "γ′ precipitate"], ["#b84e61"]),
    "nasa": (["Matrix", "Secondary γ′", "Tertiary γ′"], ["#b84e61", "#3787a5"]),
    "metaldam": (
        ["Matrix", "Austenite", "M/A", "Precipitate", "Defect"],
        ["#47a199", "#7d65a4", "#e3ad42", "#2a4052"],
    ),
    "particles": (["Background", "Particle"], ["#a94a5a"]),
    "grain": (["Grain interior", "Boundary trace"], ["#427695"]),
}
ERRORS = [
    "Correct background",
    "Correct foreground",
    "False positive",
    "False negative",
    "Class confusion",
    "Unscored",
]
ERROR_COLORS = ["#fbfcfb", "#bec7c8", "#dc863e", "#3486ab", "#8863a0", "#354954"]


def errors(ref, pred):
    code = np.full(ref.shape, 4, dtype=np.uint8)
    code[ref == 0] = 2
    code[pred == 0] = 3
    code[ref == pred] = ref[ref == pred] > 0
    code[ref == 255] = 5
    return code


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", type=Path, required=True)
    cli.add_argument("--data-root", type=Path, default=Path("data"))
    cli.add_argument("--id", required=True, help="Test field ID")
    cli.add_argument(
        "--method",
        action="append",
        nargs=2,
        required=True,
        metavar=("NAME", "DIR"),
        help="Display name and directory containing <id>.png. Repeat for each method.",
    )
    cli.add_argument(
        "--window",
        type=int,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Crop all panels in pixels from the top-left origin",
    )
    cli.add_argument("--out", type=Path, required=True, help="New PNG or PDF file")
    args = cli.parse_args()
    ext = args.out.suffix.lower()
    if ext not in (".pdf", ".png") or args.out.exists():
        cli.error("Supply a new .pdf or .png output path")
    m = json.loads(args.split.read_text())
    if args.id not in m["splits"]["test"]:
        cli.error("Field ID is outside the test split")
    r = next(row for row in m["records"] if row["id"] == args.id)
    shape = r["height"], r["width"]
    x, y, w, h = args.window or (0, 0, shape[1], shape[0])
    if min(x, y) < 0 or min(w, h) < 1 or x + w > shape[1] or y + h > shape[0]:
        cli.error("Window must fit within the field")
    crop = np.s_[y : y + h, x : x + w]
    image = read(args.data_root / r["image"])
    ref = read(args.data_root / r["mask"])
    labels, foreground = CLASSES[m["dataset"]]
    colors = ["#edf0ee", *foreground]
    if (
        image.shape[:2] != shape
        or ref.shape != shape
        or np.any((ref >= len(labels)) & (ref != 255))
    ):
        cli.error("Unexpected image grid or reference mask")
    ref = ref[crop]
    cols = len(args.method) + 1
    fig = Figure(figsize=(3.1 * cols, 6.2 * np.clip(h / w, 0.72, 1.5) + 1))
    axes = fig.subplots(2, cols)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.1, top=0.90, wspace=0.025, hspace=0.16)
    fig.suptitle(f"{args.id}   ·   {w} × {h} pixels" + (f" at ({x}, {y})" if args.window else ""))

    def panel(ax, title, pixels, palette=None):
        if palette:
            pixels = ListedColormap(palette)(pixels.astype(int), bytes=True)
        ax.imshow(pixels, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()

    panel(axes[0, 0], "Micrograph", image[crop])
    panel(axes[1, 0], "Reference", np.where(ref == 255, len(colors), ref), colors + ["#496178"])
    for i, (name, directory) in enumerate(args.method, 1):
        pred = read(Path(directory) / f"{args.id}.png")
        if pred.shape != shape or np.any(pred >= len(labels)):
            cli.error(f"Expected a class-index map on the reference grid for {name}")
        pred = pred[crop]
        panel(axes[0, i], name, pred, colors)
        panel(axes[1, i], "Class errors", errors(ref, pred), ERROR_COLORS)
    items = list(zip(labels, colors))
    if np.any(ref == 255):
        items.append(("Unscored reference", "#496178"))
    items.extend(
        (n, c)
        for i, (n, c) in enumerate(zip(ERRORS, ERROR_COLORS))
        if i < 4 or (i == 4 and len(labels) > 2) or (i == 5 and np.any(ref == 255))
    )
    handles = [Patch(label=n, facecolor=c, edgecolor="#89989f", linewidth=0.5) for n, c in items]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.08),
        frameon=False,
        fontsize=8,
        ncol=min(2 * cols, len(items)),
        handlelength=1,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    metadata = (
        dict(CreationDate=None, Creator=None, Producer=None)
        if ext == ".pdf"
        else {"Software": None}
    )
    fig.savefig(args.out, dpi=300, bbox_inches="tight", metadata=metadata)


if __name__ == "__main__":
    main()
