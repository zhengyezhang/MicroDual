"""Texture random forest and Otsu baselines fitted on labeled training fields."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude, gaussian_laplace
from sklearn.ensemble import RandomForestClassifier
from skimage.filters import threshold_otsu

from analysis.common import read, write_json
from data import Inputs

SIGMAS = (1, 2, 4, 8)
FEATURE_NAMES = ["gray", "red", "green", "blue"] + [
    f"{op}_sigma{s}" for s in SIGMAS for op in ("smooth", "gradient", "laplacian", "local_std")
]
RF_PARAMS = dict(
    n_estimators=200,
    max_depth=20,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced_subsample",
    n_jobs=2,
    random_state=13,
)
MAX_CLASS_PIXELS = 20000


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255


def grayscale(im):
    return im @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def features(im):
    gray = grayscale(im)
    planes = [gray, im[..., 0], im[..., 1], im[..., 2]]
    for s in SIGMAS:
        smooth = gaussian_filter(gray, s, mode="reflect")
        variance = gaussian_filter(gray * gray, s, mode="reflect") - smooth * smooth
        planes.extend(
            [
                smooth,
                gaussian_gradient_magnitude(gray, s, mode="reflect"),
                gaussian_laplace(gray, s, mode="reflect"),
                np.sqrt(np.maximum(variance, 0)),
            ]
        )
    return np.stack(planes, axis=-1).astype(np.float32)


def allocate(counts, limit):
    """Water-fill a class budget equally over images that contain that class."""
    counts = np.array(counts, dtype=np.int64)
    result = np.zeros_like(counts)
    remaining = min(limit, int(counts.sum()))
    while remaining:
        active = np.flatnonzero(result < counts)
        quota = max(1, remaining // len(active))
        for i in active:
            n = min(quota, int(counts[i] - result[i]), remaining)
            result[i] += n
            remaining -= n
            if not remaining:
                break
    return result


def training_samples(manifest, records):
    ids = sorted(manifest["labeled"])
    k = len(manifest["classes"])
    counts = np.zeros((len(ids), k), np.int64)
    for i, iid in enumerate(ids):
        y = read(records[iid]["mask"])
        counts[i] = [(y == c).sum() for c in range(k)]
    quotas = np.stack([allocate(counts[:, c], MAX_CLASS_PIXELS) for c in range(k)], axis=1)
    rng = np.random.default_rng(13)
    xs, ys, sampling = [], [], []
    for i, iid in enumerate(ids):
        y = read(records[iid]["mask"]).ravel()
        chosen, labels = [], []
        for c in range(k):
            candidates = np.flatnonzero(y == c)
            n = int(quotas[i, c])
            if n:
                chosen.append(rng.choice(candidates, n, replace=False))
                labels.append(np.full(n, c, np.uint8))
        if not chosen:
            continue
        indices = np.concatenate(chosen)
        f = features(rgb(records[iid]["image"])).reshape(-1, len(FEATURE_NAMES))
        xs.append(f[indices])
        ys.append(np.concatenate(labels))
        sampling.append(
            dict(id=iid, available_by_class=counts[i].tolist(), sampled_by_class=quotas[i].tolist())
        )
    x, y = np.concatenate(xs), np.concatenate(ys)
    assert set(np.unique(y)) == set(range(k))
    assert max(np.bincount(y, minlength=k)) <= MAX_CLASS_PIXELS
    return x, y, sampling


def rf_predict(model, im):
    h, w = im.shape[:2]
    f = features(im).reshape(-1, len(FEATURE_NAMES))
    prediction = np.empty(len(f), np.uint8)
    for start in range(0, len(f), 65536):
        prediction[start : start + 65536] = model.predict(f[start : start + 65536]).astype(np.uint8)
    return prediction.reshape(h, w)


def otsu_predict(im, foreground_bright):
    gray = grayscale(im)
    bright = gray > threshold_otsu(gray, nbins=256)
    return (bright if foreground_bright else ~bright).astype(np.uint8)


def fit_otsu(manifest, records):
    assert len(manifest["classes"]) == 2
    cms = [np.zeros((2, 2), np.int64), np.zeros((2, 2), np.int64)]
    for iid in manifest["labeled"]:
        bright = otsu_predict(rgb(records[iid]["image"]), True)
        y = read(records[iid]["mask"])
        valid = y != 255
        for i, pred in enumerate([1 - bright, bright]):
            cms[i] += np.bincount(2 * y[valid].astype(int) + pred[valid], minlength=4).reshape(2, 2)
    # Polarity chosen by equal-class recall on labeled training pixels only.
    recalls = [float(np.mean(np.diag(c) / np.maximum(1, c.sum(1)))) for c in cms]
    index = int(recalls[1] > recalls[0])
    return dict(
        foreground_bright=bool(index),
        training_balanced_accuracy_dark_bright=recalls,
        thresholds="per-image Otsu, 256 bins",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=["rf", "otsu"])
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = Inputs(args.split, data_root=args.data_root)
    if args.method == "otsu" and len(data.manifest["classes"]) != 2:
        p.error("Otsu requires a binary task")
    dest = args.out / "predictions"
    dest.mkdir(parents=True)
    if args.method == "rf":
        x, y, counts = training_samples(data.manifest, data.records)
        forest = RandomForestClassifier(**RF_PARAMS).fit(x, y)
        settings = dict(features=FEATURE_NAMES, samples=counts, parameters=RF_PARAMS)
    else:
        settings = fit_otsu(data.manifest, data.records)
    write_json(args.out / "settings.json", settings)
    for iid in data.manifest["splits"]["test"]:
        image = rgb(data.records[iid]["image"])
        if args.method == "rf":
            mask = rf_predict(forest, image)
        else:
            mask = otsu_predict(image, settings["foreground_bright"])
        Image.fromarray(mask).save(dest / f"{iid}.png")


if __name__ == "__main__":
    main()
