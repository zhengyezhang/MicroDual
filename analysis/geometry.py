"""Pixel-grid geometry for calibrated K439B masks."""

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from .common import read

FOUR = ndi.generate_binary_structure(2, 1)

COMMON_FIELDS = ("I0506", "I0531", "I0542", "I0569")


def interface_distance(mask, nm_per_px):
    # Every digital interface edge contributes two endpoints and one midpoint.
    h, w = mask.shape
    edges = np.zeros((2 * h + 1, 2 * w + 1), dtype=bool)
    row, col = np.nonzero(
        ((mask[:, :-1] == 1) & (mask[:, 1:] == 0)) | ((mask[:, :-1] == 0) & (mask[:, 1:] == 1))
    )
    for off in (0, 1, 2):
        edges[2 * row + off, 2 * col + 2] = True
    row, col = np.nonzero(
        ((mask[:-1, :] == 1) & (mask[1:, :] == 0)) | ((mask[:-1, :] == 0) & (mask[1:, :] == 1))
    )
    for off in (0, 1, 2):
        edges[2 * row + 2, 2 * col + off] = True
    if not edges.any():
        return np.full(mask.shape, np.inf)
    return ndi.distance_transform_edt(~edges)[1::2, 1::2] * (nm_per_px / 2)


class Regions:
    """Four-connected sections with one- and two-layer field edge exclusions."""

    def __init__(self, mask, valid, pitch=1.0):
        self.labels, n = ndi.label(mask & valid, structure=FOUR)
        self.area = np.bincount(self.labels.ravel(), minlength=n + 1)
        self.diameter = 2 * pitch * np.sqrt(self.area / np.pi)
        edge = ~ndi.binary_erosion(valid, structure=FOUR)
        self.complete = np.ones(n + 1, dtype=bool)
        self.complete[self.labels[edge]] = False
        self.complete[0] = False

        edge[:2, :] = edge[-2:, :] = True
        edge[:, :2] = edge[:, -2:] = True
        self.interior = self.complete.copy()
        self.interior[self.labels[edge]] = False


def reference(root, record):
    pitch = float(record["nm_per_px"])
    mask = read(root / record["mask"])
    if (
        not np.isfinite(pitch)
        or pitch <= 0
        or mask.ndim != 2
        or not np.isin(mask, [0, 1, 255]).all()
    ):
        raise ValueError(f"Invalid calibration or K439B reference: {record['id']}")
    return mask, pitch


def quartiles(manifest, root, records):
    if not set(COMMON_FIELDS).issubset(manifest["labeled"]):
        raise ValueError("The four common K439B calibration fields must be labeled")
    diameters = []
    for iid in COMMON_FIELDS:
        mask, pitch = reference(root, records[iid])
        regions = Regions(mask == 1, mask != 255, pitch)
        diameters.extend(regions.diameter[regions.interior])
    return np.quantile(diameters, [0.25, 0.50, 0.75])


def links(ref, pred):
    """Return all overlapping component IDs, intersection counts and IoUs."""
    both = (ref.labels > 0) & (pred.labels > 0)
    encoded = ref.labels[both].astype(np.int64) * len(pred.area) + pred.labels[both]
    pairs, counts = np.unique(encoded, return_counts=True)
    r, p = np.divmod(pairs, len(pred.area))
    return r, p, counts, counts / (ref.area[r] + pred.area[p] - counts)


def matching(edges, ref_keep, pred_keep):
    """Maximize the number of IoU >= 0.5 matches, then their summed IoU."""
    r, p, _, iou = edges
    eligible = ref_keep[r] & pred_keep[p] & (iou >= 0.5)
    if not eligible.any():
        return {}
    nr, npred = len(ref_keep), len(pred_keep)
    # A private dummy column for each reference makes a full assignment feasible.
    bonus = min(nr, npred) + 1
    costs = np.r_[-(bonus + iou[eligible]), np.ones(nr)]
    rows = np.r_[r[eligible], np.arange(nr)]
    cols = np.r_[p[eligible], npred + np.arange(nr)]
    graph = coo_matrix((costs, (rows, cols)), shape=(nr, npred + nr)).tocsr()
    rr, pp = min_weight_full_bipartite_matching(graph)
    return {int(i): int(j) for i, j in zip(rr, pp) if j < npred}


def nearest_gap(labels, region, box):
    """Minimum edge-to-edge distance between closed unit pixel squares."""
    pad = 12
    while True:
        roi = tuple(slice(max(0, s.start - pad), s.stop + pad) for s in box)
        tile = labels[roi]
        other = (tile != 0) & (tile != region)
        if other.any():
            # For center offsets dx, dy the edge offsets are max(|dx|-1, 0)
            # and max(|dy|-1, 0). Dilation implements both before the EDT.
            expanded = ndi.binary_dilation(other, structure=np.ones((3, 3)))
            gap = ndi.distance_transform_edt(~expanded)[tile == region].min()
            if gap <= pad or tile.shape == labels.shape:
                return gap
        elif tile.shape == labels.shape:
            return None
        pad *= 2


def field_measurements(regions, valid, pitch):
    """Measure full-field area and sizes, then count complete section centroids.

    The reconstructed window is exactly 3.6 by 2.7 micrometers, centered
    between pixel edges. Neighbors can lie outside it. Its number densities
    and median gaps differ slightly from the reported values.
    """
    labels = regions.labels
    diam = regions.diameter[regions.complete]
    result = dict(
        area_pct=100 * np.count_nonzero(labels) / int(valid.sum()),
        mean_nm=float(diam.mean()) if diam.size else None,
        d50_nm=float(np.median(diam)) if diam.size else None,
        d90_nm=float(np.quantile(diam, 0.9)) if diam.size else None,
        number_density_um2=None,
        median_gap_nm=None,
    )
    size = np.array([2700, 3600]) / pitch
    if (size > labels.shape).any():
        return result
    left = (np.array(labels.shape) - size) / 2
    right = left + size
    ids = np.flatnonzero(regions.complete)
    boxes = ndi.find_objects(labels)
    centers = ndi.center_of_mass(labels > 0, labels, ids) if len(ids) else []
    gaps = []
    n = 0
    for label, center in zip(ids, centers):
        point = np.array(center) + 0.5
        if np.all(left <= point) and np.all(point < right):
            n += 1
            gap = nearest_gap(labels, label, boxes[label - 1])
            if gap is not None:
                gaps.append(gap * pitch)
    result.update(
        number_density_um2=n / (3.6 * 2.7), median_gap_nm=float(np.median(gaps)) if gaps else None
    )
    return result
