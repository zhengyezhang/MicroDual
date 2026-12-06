"""Measure K439B area, contours, component matches and size distributions."""

from collections import Counter
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import wasserstein_distance

from .common import inputs, parser, read, write_csv, write_json
from .geometry import (
    Regions,
    field_measurements,
    interface_distance,
    links,
    matching,
    quartiles,
    reference,
)
from .metrics import boundary_scores, mean, ratio


def fine_status(ref, pred, edges, selected, pitch):
    """Classify fine sections by the connected groups of the any-overlap graph."""
    r, p, counts, iou = edges
    offset = len(ref.area)
    size = offset + len(pred.area)
    adjacency = coo_matrix((counts, (r, offset + p)), shape=(size, size))
    _, groups = connected_components(adjacency, directed=False)
    ref_groups, pred_groups = groups[:offset], groups[offset:]
    rb = ndi.find_objects(ref.labels)
    pb = ndi.find_objects(pred.labels)
    for i in selected:
        rs = np.flatnonzero(ref_groups == ref_groups[i])
        ps = np.flatnonzero(pred_groups == ref_groups[i])
        row = dict(
            region_id=int(i),
            ref_area_px=int(ref.area[i]),
            ref_diameter_nm=ref.diameter[i],
            group_references=len(rs),
            group_predictions=len(ps),
            overlap_px=int(counts[r == i].sum()),
        )
        if len(ps) == 1:
            j = ps[0]
            row.update(partner=int(j), pred_area_px=int(pred.area[j]))
        if len(ps) == 0:
            row["status"] = "omitted"
        elif len(ps) == len(rs) == 1 and not pred.interior[j]:
            row["status"] = "border_partner"
        elif len(ps) == len(rs) == 1:
            box = tuple(
                slice(min(a.start, b.start) - 1, max(a.stop, b.stop) + 1)
                for a, b in zip(rb[i - 1], pb[j - 1])
            )
            t = ref.labels[box] == i
            v = pred.labels[box] == j
            score = boundary_scores(v, t, np.ones_like(t))
            row.update(
                status="one_to_one",
                object_iou=iou[r == i].item(),
                assd_nm=score["ASD_px"] * pitch,
                diameter_error_nm=pred.diameter[j] - ref.diameter[i],
            )
        elif len(ps) == 1:
            row["status"] = "merge"
        elif len(rs) == 1:
            row["status"] = "split"
        else:
            row["status"] = "complex"
        yield row


def population(regions, linked_ids, complete_links, strong_links, matches):
    counts = Counter(strong_links)
    overlap, both = set(linked_ids), set(complete_links)
    for i in np.flatnonzero(regions.complete):
        yield dict(
            region_id=int(i),
            area_px=int(regions.area[i]),
            diameter_nm=regions.diameter[i],
            interior=int(regions.interior[i]),
            zero_overlap=int(i not in overlap),
            border_overlap_only=int(i in overlap and i not in both),
            degree_10pct=counts[i],
            matched_partner=matches.get(i),
        )


def analyze(iid, truth, prediction, pitch, fine_cut):
    valid = truth != 255
    if prediction.shape != truth.shape or not np.isin(prediction[valid], [0, 1]).all():
        raise ValueError(f"Invalid prediction: {iid}")
    ref = Regions(truth == 1, valid, pitch)
    pred = Regions(prediction == 1, valid, pitch)
    edges = links(ref, pred)
    r, p, counts, ious = edges
    both = ref.complete[r] & pred.complete[p]
    strong = both & (counts * 10 >= np.minimum(ref.area[r], pred.area[p]))
    matches = matching(edges, ref.complete, pred.complete)
    selected = np.flatnonzero(ref.interior & (ref.diameter <= fine_cut))
    fine = [
        dict(id=iid, matched_partner=matches.get(row["region_id"]), **row)
        for row in fine_status(ref, pred, edges, selected, pitch)
    ]
    pairs = [
        dict(
            id=iid,
            ref_id=int(i),
            pred_id=int(j),
            iou=score,
            ref_diameter_nm=ref.diameter[i],
            pred_diameter_nm=pred.diameter[j],
            diameter_error_nm=pred.diameter[j] - ref.diameter[i],
        )
        for i, j, score in zip(r, p, ious)
        if matches.get(i) == j
    ]
    field = dict(
        id=iid,
        pitch_nm=pitch,
        matched=len(pairs),
        diameter_MAE_nm=mean(abs(v["diameter_error_nm"]) for v in pairs),
        W1_nm=float(wasserstein_distance(ref.diameter[ref.complete], pred.diameter[pred.complete]))
        if ref.complete.any() and pred.complete.any()
        else None,
        fine=len(fine),
        fine_matched=sum(v["matched_partner"] is not None for v in fine),
    )
    statuses = Counter(v["status"] for v in fine)
    for status in ("omitted", "one_to_one", "merge", "split", "complex", "border_partner"):
        field["fine_" + status] = statuses[status]
    field["fine_missed_pct"] = ratio(100 * statuses["omitted"], len(fine))
    field["fine_merge_partners"] = len({v["partner"] for v in fine if v["status"] == "merge"})
    all_regions = []
    for pop, reg, ids, assignment in (
        ("ref", ref, r, matches),
        ("pred", pred, p, {v: k for k, v in matches.items()}),
    ):
        rows = list(population(reg, ids, ids[both], ids[strong], assignment))
        all_regions.extend(dict(id=iid, population=pop, **v) for v in rows)
        field[pop + "_complete"] = len(rows)
        field[pop + "_missed"] = sum(v["zero_overlap"] for v in rows)
        field[pop + "_border_only"] = sum(v["border_overlap_only"] for v in rows)
        field[pop + "_isolated"] = sum(v["degree_10pct"] == 0 for v in rows)
        field[pop + "_excess_links"] = sum(max(v["degree_10pct"] - 1, 0) for v in rows)
        field.update({pop + "_" + k: v for k, v in field_measurements(reg, valid, pitch).items()})
    near = interface_distance(truth, pitch) < 10
    fp, fn = (prediction == 1) & (truth == 0), (prediction == 0) & (truth == 1)
    scale = 100 / valid.sum()
    field.update(
        fp=int(fp.sum()),
        fn=int(fn.sum()),
        fp_near=int((fp & near).sum()),
        fn_near=int((fn & near).sum()),
        fp_pp=scale * fp.sum(),
        fn_pp=scale * fn.sum(),
        mean_area_pct=(field["pred_area_pct"] + field["ref_area_pct"]) / 2,
        area_bias_pp=field["pred_area_pct"] - field["ref_area_pct"],
    )
    field["near_bias_pp"] = scale * (field["fp_near"] - field["fn_near"])
    field["area_MAE_pp"] = abs(field["area_bias_pp"])
    return field, pairs, fine, all_regions


def diameter_cdf(regions, ids):
    for pop in ("ref", "pred"):
        series = [
            np.sort(
                [v["diameter_nm"] for v in regions if v["id"] == iid and v["population"] == pop]
            )
            for iid in ids
        ]
        grid = np.unique(np.concatenate(series))
        if not grid.size:
            continue
        cdf = np.mean(
            [np.searchsorted(v, grid, side="right") / len(v) for v in series if v.size], axis=0
        )
        for d, value in zip(grid, cdf):
            yield dict(population=pop, diameter_nm=d, field_mean_cdf=value)


def summarize(fields):
    counts = [k for k, v in fields[0].items() if type(v) is int]
    totals = {k: sum(row[k] for row in fields) for k in counts}
    means = {
        k: mean(row[k] for row in fields)
        for k in fields[0]
        if k not in counts and k not in ("id", "group")
    }
    bias = [r["area_bias_pp"] for r in fields]
    return dict(
        fields=len(fields),
        totals=totals,
        field_means=means,
        area_bias_sd_pp=float(np.std(bias, ddof=1)) if len(fields) > 1 else None,
        near_error_fraction=ratio(
            totals["fp_near"] + totals["fn_near"], totals["fp"] + totals["fn"]
        ),
    )


def ordering(fields, metric):
    """Count strict rank reversals between fields in different overlap groups.

    Groups describe spatial overlap within one series. Pairs can share fields
    and do not represent independent specimens.
    """
    summary = dict(pairs=0, reversed=0, reference_ties=0, prediction_ties=0)
    for a, b in combinations(fields, 2):
        if not a["group"] or not b["group"] or a["group"] == b["group"]:
            continue
        keys = ("ref_" + metric, "pred_" + metric)
        if any(a[k] is None or b[k] is None for k in keys):
            continue
        ref, pred = (a[k] - b[k] for k in keys)
        summary["pairs"] += 1
        summary["reversed"] += int(ref * pred < 0)
        summary["reference_ties"] += int(ref == 0)
        summary["prediction_ties"] += int(pred == 0)
    return summary


def main():
    cli = parser(__doc__)
    cli.add_argument("--sht", default="I0506", help="Fixed SHT training reference field")
    args = cli.parse_args()
    manifest, records, ids = inputs(args, calibrated=True)
    cuts = quartiles(manifest, args.data_root, records)
    if args.sht not in manifest["labeled"]:
        raise ValueError("SHT comparison requires a labeled training reference")
    mask, pitch = reference(args.data_root, records[args.sht])
    baseline = field_measurements(Regions(mask == 1, mask != 255, pitch), mask != 255, pitch)
    fields, pairs, fine, regions = [], [], [], []
    for iid in ids:
        truth, pitch = reference(args.data_root, records[iid])
        pred = read(args.predictions / f"{iid}.png")
        field, matched, small, sections = analyze(iid, truth, pred, pitch, cuts[0])
        field["group"] = records[iid].get("group")
        for metric, fixed in baseline.items():
            for pop in ("ref", "pred"):
                value = field[pop + "_" + metric]
                field[pop + "_minus_sht_" + metric] = (
                    value - fixed if fixed is not None and value is not None else None
                )
        fields.append(field)
        pairs.extend(matched)
        fine.extend(small)
        regions.extend(sections)
    groups = {row["group"] for row in fields}
    if None not in groups and len(groups) > 1:
        for row in fields:
            correction = mean(
                other["area_bias_pp"] for other in fields if other["group"] != row["group"]
            )
            row["corrected_area_MAE_pp"] = abs(row["area_bias_pp"] - correction)
    summary = summarize(fields)
    summary["between_groups"] = {
        metric: ordering(fields, metric) for metric in ("area_pct", "d50_nm")
    }
    summary.update(diameter_cuts_nm=cuts.tolist(), sht_id=args.sht, sht=baseline)
    summary["sign_reversals"] = {}
    for metric in baseline:
        diffs = [(v["ref_minus_sht_" + metric], v["pred_minus_sht_" + metric]) for v in fields]
        summary["sign_reversals"][metric] = sum(
            int(a * b < 0) for a, b in diffs if a is not None and b is not None
        )
    write_csv(args.out / "fields.csv", fields)
    write_csv(args.out / "matched_pairs.csv", pairs)
    write_csv(args.out / "fine_objects.csv", fine)
    write_csv(args.out / "regions.csv", regions)
    write_csv(args.out / "diameter_cdf.csv", list(diameter_cdf(regions, ids)))
    write_json(args.out / "k439b.json", summary)


if __name__ == "__main__":
    main()
