"""Stratify K439B central-crop teacher predictions by size and interface distance."""

import numpy as np

from .common import inputs, parser, read, write_csv, write_json
from .contrast import measure, summarize_contrast
from .geometry import COMMON_FIELDS, Regions, interface_distance, quartiles, reference
from .metrics import ratio

DISTANCE = [10.0, 25.0, 50.0]
COUNTS = ("reference_px", "accepted_px", "correct_px")


def read_teacher(path):
    with np.load(path, allow_pickle=False) as data:
        if "probability" in data:
            q = data["probability"]
            if q.shape != (2, 392, 392) or not np.allclose(q.sum(0), 1):
                raise ValueError(f"Invalid class probabilities in {path}")
            pred, confidence = q.argmax(0), q.max(0)
        else:
            pred, confidence = data["pred"], data["confidence"]
    if (
        confidence.shape != (392, 392)
        or pred.shape != confidence.shape
        or not np.isin(pred, [0, 1]).all()
        or confidence.dtype != np.float32
        or not ((0 <= confidence) & (confidence <= 1)).all()
    ):
        raise ValueError(f"Expected K439B class indices and float32 confidence in {path}")
    return pred, confidence >= np.float32(0.95)


def proportions(n, accepted, correct):
    return dict(
        reference_px=n,
        accepted_px=accepted,
        correct_px=correct,
        coverage=ratio(accepted, n),
        accepted_accuracy=ratio(correct, accepted),
        correct_support=ratio(correct, n),
    )


def pool(rows):
    return proportions(*(sum(v[key] for v in rows) for key in COUNTS))


def cells(mask, pitch, pred, accepted, cuts):
    sections = Regions(mask == 1, mask != 255, pitch)
    labels = sections.labels
    size_bin = np.searchsorted(cuts, sections.diameter, side="left")
    distance_bin = np.searchsorted(DISTANCE, interface_distance(mask, pitch), side="right")
    correct = accepted & (pred == mask)
    table, geometry = [], []
    for j in range(4):
        selected = sections.interior & (size_bin == j)
        d = sections.diameter[selected]
        circle_band = 1 - np.maximum(0, 1 - 20 / d) ** 2
        geometry.append(
            dict(
                diameter_bin=j + 1,
                sections=int(selected.sum()),
                circle_band_px=float(circle_band @ sections.area[selected]),
            )
        )
        for k in range(4):
            pix = selected[labels] & (distance_bin == k)
            table.append(
                dict(
                    diameter_bin=j + 1,
                    distance_bin=k + 1,
                    particles=len(np.unique(labels[pix])),
                    **proportions(
                        int(pix.sum()), int((pix & accepted).sum()), int((pix & correct).sum())
                    ),
                )
            )
    return table, geometry


def main():
    cli = parser(__doc__)
    cli.add_argument(
        "--contrast",
        action="store_true",
        help="Also stratify confidence by grayscale contrast across 10 nm bands",
    )
    args = cli.parse_args()
    manifest, records, ids = inputs(args, calibrated=True)
    cuts = quartiles(manifest, args.data_root, records)
    summary = dict(threshold=0.95, diameter_cuts_nm=cuts.tolist(), distance_cuts_nm=DISTANCE)
    contrast = []
    if args.contrast:
        training = []
        for iid in COMMON_FIELDS:
            truth, pitch = reference(args.data_root, records[iid])
            image = read(args.data_root / records[iid]["image"], gray=True)
            training.extend(dict(id=iid, **v) for v in measure(image, truth, pitch))
        terciles = np.quantile([v["abs_contrast"] for v in training], [1 / 3, 2 / 3])
        summary["contrast_terciles"] = terciles.tolist()
        write_csv(args.out / "contrast_training_regions.csv", training)
    rows, shapes = [], []
    for iid in ids:
        truth, pitch = reference(args.data_root, records[iid])
        if min(truth.shape) < 392:
            raise ValueError(f"{iid} is smaller than the central crop")
        crop = tuple(slice((n - 392) // 2, (n - 392) // 2 + 392) for n in truth.shape)
        truth = truth[crop]
        pred, accepted = read_teacher(args.predictions / f"{iid}.npz")
        table, geometry = cells(truth, pitch, pred, accepted, cuts)
        rows.extend(dict(id=iid, **v) for v in table)
        shapes.extend(geometry)
        if args.contrast:
            image = read(args.data_root / records[iid]["image"], gray=True)[crop]
            for v in measure(image, truth, pitch, accepted, pred == truth):
                size = int(np.searchsorted(cuts, v["diameter_nm"], side="left")) + 1
                level = np.searchsorted(terciles, v["abs_contrast"], side="left")
                contrast.append(
                    dict(
                        id=iid,
                        diameter_bin=size,
                        contrast_bin=("low", "middle", "high")[level],
                        **v,
                    )
                )
    totals, sizes = [], []
    for j in range(1, 5):
        size_rows = [v for v in rows if v["diameter_bin"] == j]
        shape = [v for v in shapes if v["diameter_bin"] == j]
        all_pixels = pool(size_rows)
        near = pool([v for v in size_rows if v["distance_bin"] == 1])
        sizes.append(
            dict(
                diameter_bin=j,
                sections=sum(v["sections"] for v in shape),
                inner_band_fraction=ratio(near["reference_px"], all_pixels["reference_px"]),
                circle_estimate=ratio(
                    sum(v["circle_band_px"] for v in shape), all_pixels["reference_px"]
                ),
                **all_pixels,
            )
        )
        for k in range(1, 5):
            part = [v for v in size_rows if v["distance_bin"] == k]
            totals.append(
                dict(
                    diameter_bin=j,
                    distance_bin=k,
                    particles=sum(v["particles"] for v in part),
                    **pool(part),
                )
            )
    summary.update(
        by_size=sizes,
        all_eligible=pool(rows),
        below_10nm=pool([v for v in rows if v["distance_bin"] == 1]),
        at_least_10nm=pool([v for v in rows if v["distance_bin"] > 1]),
    )
    write_csv(args.out / "cell_per_field.csv", rows)
    write_csv(args.out / "cell_totals.csv", totals)
    if args.contrast:
        write_csv(args.out / "contrast_test_regions.csv", contrast)
        summarize_contrast(args.out, contrast, ids)
    write_json(args.out / "teacher_spatial.json", summary)


if __name__ == "__main__":
    main()
