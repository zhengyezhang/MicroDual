"""Score class-index test masks on their native analysis grid."""

import numpy as np
from scipy import ndimage as ndi

from .common import inputs, parser, read, write_csv, write_json
from .geometry import FOUR, Regions, links, matching


def mean(values):
    a = [float(x) for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(a)) if a else None


def ratio(a, b):
    return float(a / b) if b else None


def scores(cm):
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    den = cm.sum(0) + cm.sum(1)
    iou = [ratio(int(tp[c]), int(union[c])) for c in range(len(tp))]
    dice = [ratio(int(2 * tp[c]), int(den[c])) for c in range(len(tp))]
    return {
        "mIoU": mean(iou),
        "macro_Dice": mean(dice),
        "IoU": iou,
        "Dice": dice,
        "confusion": cm.tolist(),
    }


def boundary(mask, valid):
    # Inner four-neighbor contour; ignore the invalid/image-edge neighborhood.
    return (mask & ~ndi.binary_erosion(mask, structure=FOUR)) & ndi.binary_erosion(
        valid, structure=FOUR
    )


def boundary_scores(pred, truth, valid):
    bp, bt = boundary(pred, valid), boundary(truth, valid)
    npred, ntruth = int(bp.sum()), int(bt.sum())
    out = {
        "pred_boundary_pixels": npred,
        "true_boundary_pixels": ntruth,
        "boundary_empty_case": "both"
        if not (npred or ntruth)
        else "prediction"
        if not npred
        else "reference"
        if not ntruth
        else "neither",
    }
    if not (npred and ntruth):
        for tolerance in (1, 2):
            out[f"BF1_{tolerance}px"] = 0.0 if npred or ntruth else None
        out.update(ASD_px=None, HD95_px=None)
        return out
    dist_truth = ndi.distance_transform_edt(~bt)[bp]
    dist_pred = ndi.distance_transform_edt(~bp)[bt]
    for tolerance in (1, 2):
        precision, recall = np.mean(dist_truth <= tolerance), np.mean(dist_pred <= tolerance)
        out[f"BF1_{tolerance}px"] = (
            float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        )
    out["ASD_px"] = float((dist_truth.sum() + dist_pred.sum()) / (npred + ntruth))
    out["HD95_px"] = float(max(np.percentile(dist_truth, 95), np.percentile(dist_pred, 95)))
    return out


def calculate_image(pred, truth, classes):
    k = len(classes)
    if pred.shape != truth.shape or truth.ndim != 2:
        raise ValueError(f"Prediction/reference shape mismatch: {pred.shape}, {truth.shape}")
    valid = truth != 255
    n = int(valid.sum())
    if not n or any(np.any((x[valid] < 0) | (x[valid] >= k)) for x in (pred, truth)):
        raise ValueError("Empty valid region or out-of-range class index")
    cm = np.bincount(k * truth[valid].astype(np.int64) + pred[valid], minlength=k * k).reshape(k, k)
    metrics = scores(cm)
    rows = []
    for c, name in enumerate(classes):
        t, p = (truth == c) & valid, (pred == c) & valid
        fp, fn = int((p & ~t).sum()), int((t & ~p).sum())
        a, b = int(t.sum()), int(p.sum())
        rows.append(
            {
                "class_id": c,
                "class_name": name,
                "valid_pixels": n,
                "true_area_px": a,
                "predicted_area_px": b,
                "FP_px": fp,
                "FN_px": fn,
                "TP_px": int((p & t).sum()),
                "class_present_reference": bool(a),
                "class_present_prediction": bool(b),
                "class_IoU": metrics["IoU"][c],
                "class_Dice": metrics["Dice"][c],
                "image_mIoU": metrics["mIoU"],
                "image_macro_Dice": metrics["macro_Dice"],
                "true_area_fraction": a / n,
                "predicted_area_fraction": b / n,
                "FP_fraction_pp": 100 * fp / n,
                "FN_fraction_pp": 100 * fn / n,
                "signed_area_bias_pp": 100 * (fp - fn) / n,
                "area_abs_error_pp": 100 * abs(fp - fn) / n,
                "symmetric_difference_pp": 100 * (fp + fn) / n,
                "cancellation_ratio": abs(fp - fn) / (fp + fn) if fp + fn else 0.0,
                **boundary_scores(p, t, valid),
            }
        )
    return cm, rows


def local_area_scores(pred, truth, classes):
    valid = truth != 255
    yy, xx = np.arange(0, truth.shape[0], 64), np.arange(0, truth.shape[1], 64)

    def window_sum(a):
        return np.add.reduceat(
            np.add.reduceat(a, yy, axis=0, dtype=np.int64), xx, axis=1, dtype=np.int64
        )

    den = window_sum(valid)
    usable = den > 0
    return [
        {
            "class_id": c,
            "local_area_windows_64px": int(usable.sum()),
            "local_area_MAE_64px_pp": float(
                np.mean(
                    100
                    * np.abs(window_sum((pred == c) & valid) - window_sum((truth == c) & valid))[
                        usable
                    ]
                    / den[usable]
                )
            ),
        }
        for c in range(len(classes))
    ]


def main():
    args = parser(__doc__).parse_args()
    manifest, records, ids = inputs(args)
    classes = manifest["classes"]
    pooled = np.zeros((len(classes), len(classes)), dtype=np.int64)
    fields = []
    for iid in ids:
        truth = read(args.data_root / records[iid]["mask"])
        pred = read(args.predictions / f"{iid}.png")
        cm, rows = calculate_image(pred, truth, classes)
        pooled += cm
        for row, local in zip(rows, local_area_scores(pred, truth, classes)):
            row.update(id=iid, **local)
            c = row["class_id"]
            if manifest["dataset"] == "nasa" and c != 0:
                ref = Regions(truth == c, truth != 255)
                est = Regions(pred == c, truth != 255)
                edges = links(ref, est)
                row.update(
                    complete_reference_sections=int(ref.complete.sum()),
                    matched_sections=len(matching(edges, ref.complete, est.complete)),
                    zero_overlap_sections=len(set(np.flatnonzero(ref.complete)) - set(edges[0])),
                )
            fields.append(row)

    fg = [row for row in fields if row["class_id"] != 0]
    summary = dict(dataset=manifest["dataset"], classes=classes, fields=len(ids), **scores(pooled))
    keys = (
        "BF1_1px",
        "BF1_2px",
        "ASD_px",
        "HD95_px",
        "local_area_MAE_64px_pp",
        "signed_area_bias_pp",
        "FP_fraction_pp",
        "FN_fraction_pp",
    )
    summary.update({key: mean(row[key] for row in fg) for key in keys})
    summary["area_MAE_pp"] = mean(row["area_abs_error_pp"] for row in fg)
    # The union of the foreground classes is the complement of class zero.
    summary["foreground_union_area_MAE_pp"] = mean(
        row["area_abs_error_pp"] for row in fields if row["class_id"] == 0
    )
    summary["foreground_pairs"] = len(fg)
    summary["defined_BF1_pairs"] = sum(row["BF1_1px"] is not None for row in fg)
    summary["defined_distance_pairs"] = sum(row["ASD_px"] is not None for row in fg)
    write_csv(args.out / "metrics_by_field.csv", fields)
    write_json(args.out / "metrics.json", summary)


if __name__ == "__main__":
    main()
