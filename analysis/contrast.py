"""Reference band contrast and teacher confidence inside K439B precipitates."""

import numpy as np
from scipy import ndimage as ndi

from .common import write_csv
from .geometry import Regions, interface_distance

WIDTH = 10.0
MIN_PIXELS = 5


def measure(sem, truth, pitch, accepted=None, correct=None):
    h, w = truth.shape
    sections = Regions(truth == 1, truth != 255, pitch)
    labels, keep, diam = sections.labels, sections.interior, sections.diameter
    bounds = ndi.find_objects(labels)
    pad = int(np.ceil(WIDTH / pitch)) + 2
    external_count = np.zeros(labels.shape, dtype=np.int32)
    tiles = []
    for label, b in enumerate(bounds, 1):
        yy, xx = b
        roi = (
            slice(max(0, yy.start - pad), min(h, yy.stop + pad)),
            slice(max(0, xx.start - pad), min(w, xx.stop + pad)),
        )
        l = labels[roi]
        fg = l == label
        # In a degenerate all-foreground patch the original component already hits its perimeter.
        if fg.all():
            continue
        distance = interface_distance(fg.astype(np.uint8), pitch)
        inside = fg & (distance < WIDTH)
        outside = (truth[roi] == 0) & (distance < WIDTH)
        # All components participate, including excluded or neighbouring partial particles.
        external_count[roi] += outside
        if not keep[label]:
            continue
        # Conservative guard ensuring complete sampling of the external band around the component.
        guard = int(np.ceil(WIDTH / pitch)) + 1
        if min(yy.start, h - yy.stop, xx.start, w - xx.stop) < guard:
            continue
        if ((truth[roi] == 255) & (distance <= WIDTH + pitch)).any():
            continue
        tiles.append((label, roi, inside, outside))
    result = []
    for label, roi, inside, ext in tiles:
        outer = ext & (external_count[roi] == 1)
        ni, no = int(inside.sum()), int(outer.sum())
        if min(ni, no) < MIN_PIXELS:
            continue
        crop = sem[roi]
        ci = float(crop[inside].mean())
        co = float(crop[outer].mean())
        r = dict(
            region_id=label,
            diameter_nm=float(diam[label]),
            interior_band_px=ni,
            exterior_unique_band_px=no,
            exterior_shared_excluded_px=int((ext & ~outer).sum()),
            interior_mean=ci,
            exterior_mean=co,
            abs_contrast=abs(ci - co),
        )
        if accepted is not None:
            acc = accepted[roi]
            r.update(
                reference_px=ni,
                accepted_px=int((inside & acc).sum()),
                correct_px=int((inside & acc & correct[roi]).sum()),
            )
        result.append(r)
    return result


def group_summary(part):
    sums = {k: sum(r[k] for r in part) for k in ["reference_px", "accepted_px", "correct_px"]}
    return dict(
        particles=len(part),
        fields=len({r["id"] for r in part}),
        **sums,
        correct_support=sums["correct_px"] / sums["reference_px"] if sums["reference_px"] else None,
    )


def summarize_contrast(out, test, ids):
    summ = []
    fields = []
    paired = []
    paired_means = []
    for j in range(1, 5):
        for band in ["low", "middle", "high"]:
            part = [r for r in test if r["diameter_bin"] == j and r["contrast_bin"] == band]
            summ.append(dict(diameter_bin=j, contrast_bin=band, **group_summary(part)))
            for iid in ids:
                fields.append(
                    dict(
                        id=iid,
                        diameter_bin=j,
                        contrast_bin=band,
                        **group_summary([r for r in part if r["id"] == iid]),
                    )
                )
        for iid in ids:
            scores = {
                r["contrast_bin"]: r["correct_support"]
                for r in fields
                if r["id"] == iid and r["diameter_bin"] == j
            }
            if scores["low"] is not None and scores["high"] is not None:
                paired.append(
                    dict(
                        id=iid,
                        diameter_bin=j,
                        low=scores["low"],
                        high=scores["high"],
                        delta_high_minus_low_pp=100 * (scores["high"] - scores["low"]),
                    )
                )
        vals = [r["delta_high_minus_low_pp"] for r in paired if r["diameter_bin"] == j]
        paired_means.append(
            dict(
                diameter_bin=j,
                paired_fields=len(vals),
                mean_delta_high_minus_low_pp=float(np.mean(vals)) if vals else None,
                median_delta_high_minus_low_pp=float(np.median(vals)) if vals else None,
                fields_positive=int(np.count_nonzero(np.array(vals) > 0)),
            )
        )
    for name, rows in [
        ("contrast_cell_totals", summ),
        ("contrast_cell_per_field", fields),
        ("contrast_paired_fields", paired),
        ("contrast_paired_summary", paired_means),
    ]:
        write_csv(out / (name + ".csv"), rows)
