"""Convert source micrographs and masks to the grids in the fixed splits.

Pass --raw the directory containing the following source folders.

  gamma      images/ and masks/ with <id>.png and class indices 0 or 1
  nasa       train/, train_annot/, val/, val_annot/, test/, test_annot/ in Super1
  metaldam   MetalDAM/ and Additive_unlabeled_publish/
  particles  Low_Mag_Source_Files/ and High_Mag_Source_Files/
  grain      RG/ and RGMask/ in GRAIN DATA SET

Alternatively, --archive reads prepared PNGs directly from a MicroDual
experiment ZIP. Prepare gamma once for all three label budgets.
"""

import argparse
import io
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter


def particles(root, record):
    high = record["id"].startswith("P_high_")
    folder = root / ("High_Mag_Source_Files" if high else "Low_Mag_Source_Files")
    source = Path(record["source_image"])
    labels = source.with_name(source.stem + "_label.tif")
    less = folder / "Less-Certain_Labels"
    confident = folder / "Confident-Labels"
    image = Image.open(less / source).convert("L")
    # The high-magnification source release reverses the two label directories.
    inner, outer = (less, confident) if high else (confident, less)
    inner = np.asarray(Image.open(inner / labels)) > 0
    outer = np.asarray(Image.open(outer / labels)) > 0
    if inner.shape != outer.shape or inner.shape != (image.height, image.width):
        raise ValueError(f"Mismatched particle image and label grids for {source}")
    mask = np.zeros(inner.shape, dtype=np.uint8)
    mask[outer] = 255
    mask[inner] = 1
    if high:
        factor = {(3840, 2400): 2, (7680, 4800): 4}[image.size]
        mean = uniform_filter(np.asarray(image, dtype=np.float32), size=3, mode="mirror")
        image = Image.fromarray(np.rint(mean[::factor, ::factor]).astype(np.uint8))
        mask = mask[::factor, ::factor]
    return image.convert("RGB"), mask


def convert(dataset, root, record):
    key = record["id"]
    if dataset == "particles":
        return particles(root, record)
    if dataset == "nasa":
        source = Path(record["source_image"])
        image = Image.open(root / source).convert("RGB")
        path = root / (source.parent.name + "_annot") / (source.stem + "_mask.tif")
        colors = np.asarray(Image.open(path).convert("RGB"))
        mask = np.zeros(colors.shape[:2], dtype=np.uint8)
        mask[np.all(colors == [0, 0, 255], axis=-1)] = 1
        mask[np.all(colors == [255, 0, 0], axis=-1)] = 2
    elif dataset == "grain":
        image = Image.open(root / "RG" / f"{key}.jpg").convert("RGB")
        path = root / "RGMask" / f"RGMask{key[2:]}.jpg"
        mask = (np.asarray(Image.open(path).convert("L")) < 128).astype(np.uint8)
    elif dataset == "gamma":
        image = Image.open(root / "images" / f"{key}.png").convert("RGB")
        mask = np.asarray(Image.open(root / "masks" / f"{key}.png"))[:768]
        image = image.crop((0, 0, image.width, min(768, image.height)))
    elif dataset == "metaldam":
        if record["mask"] is None:
            name = key.removeprefix("extra_")
            image = Image.open(root / "Additive_unlabeled_publish" / f"{name}.tif").convert("RGB")
            return image.crop((0, 0, image.width, image.height - 66)), None
        image = Image.open(root / "MetalDAM" / "images" / f"{key}.jpg").convert("RGB")
        mask = np.asarray(Image.open(root / "MetalDAM" / "labels" / f"{key}.png"))
        if mask.ndim == 3 and np.all(mask == mask[..., :1]):
            mask = mask[..., 0]
        image = image.crop((0, 0, image.width, min(mask.shape[0], image.height)))
    else:
        raise ValueError(dataset)
    return image, mask


def from_archive(archive, dataset, record):
    name = "rg" if dataset == "grain" else dataset
    base = f"MicroDual_experiments/01_datasets/{name}"

    def read(kind):
        return Image.open(io.BytesIO(archive.read(f"{base}/{kind}/{record['id']}.png")))

    image = read("images").convert("RGB")
    mask = np.asarray(read("masks")) if record["mask"] else None
    return image, mask


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dataset", required=True, choices=["gamma", "nasa", "metaldam", "particles", "grain"]
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw", type=Path, help="Directory with extracted source files")
    source.add_argument("--archive", type=Path, help="Experiment ZIP containing prepared PNGs")
    parser.add_argument(
        "--data-root", required=True, type=Path, help="Output root for a new dataset folder"
    )
    args = parser.parse_args()
    dataset = args.dataset
    path = Path(__file__).parent / "splits" / f"{dataset}.json"
    manifest = json.loads(path.read_text())
    folder = args.data_root / dataset
    if folder.exists():
        parser.error(f"Output folder already exists: {folder}")
    args.data_root.mkdir(parents=True, exist_ok=True)
    source = ZipFile(args.archive) if args.archive else nullcontext()
    with source as archive, TemporaryDirectory(dir=args.data_root) as tmp:
        root = Path(tmp)
        (root / dataset).mkdir()
        for r in manifest["records"]:
            image, mask = (
                from_archive(archive, dataset, r) if archive else convert(dataset, args.raw, r)
            )
            if image.size != (r["width"], r["height"]):
                raise ValueError(f"Unexpected image size for {r['id']}")
            if mask is not None:
                if mask.shape != (image.height, image.width):
                    raise ValueError(f"Unexpected mask shape for {r['id']}")
                valid = (mask >= 0) & (mask < len(manifest["classes"]))
                if dataset == "particles":
                    valid |= mask == 255
                if not valid.all():
                    raise ValueError(f"Unexpected class index for {r['id']}")
                Image.fromarray(mask.astype(np.uint8)).save(root / r["mask"])
            image.save(root / r["image"])
        (root / dataset).rename(folder)
    print(f"Prepared {len(manifest['records'])} {dataset} images.")


if __name__ == "__main__":
    main()
