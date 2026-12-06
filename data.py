"""Field splits, native-resolution crops, and paired strong views."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
SEED = 13


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


class Inputs:
    def __init__(self, split, method="microdual", data_root="data"):
        self.manifest = m = json.loads(Path(split).read_text(encoding="utf-8"))
        self.method = method
        self.name = m["dataset"]
        self.batch, self.size = (4, 320) if method == "camt" else (2, 392)
        self.images, self.masks = {}, {}
        self.records = {}
        for record in m["records"]:
            iid = record["id"]
            if not iid or Path(iid).name != iid or iid in self.records:
                raise ValueError(f"Invalid or duplicate field ID: {iid}")
            self.records[iid] = {
                key: Path(data_root) / record[key] if record.get(key) else None
                for key in ("image", "mask")
            }
        train = m["labeled"] + m["unlabeled"]
        self.heldout = m["splits"]["val"] + m["splits"]["test"]
        ids = train + self.heldout
        if len(ids) != len(set(ids)) or set(ids) - self.records.keys():
            raise ValueError("Field IDs must be unique across roles and listed in records")
        if sorted(train) != sorted(m["splits"]["train"]):
            raise ValueError("Labeled and unlabeled IDs must partition the training split")
        if method == "camt":
            from camt_adapter import make_train_transforms

            self.lt, self.ut = make_train_transforms(ROOT / "vendor/camt")

    def _mask(self, iid, shape):
        mask = np.array(Image.open(self.records[iid]["mask"]))
        k = len(self.manifest["classes"])
        if (
            mask.shape != shape
            or np.any(mask < 0)
            or np.any((mask >= k) & (mask != 255))
            or not np.any(mask != 255)
        ):
            raise ValueError(f"Expected class IDs 0..{k - 1} or ignore value 255 in {iid}")
        return mask.astype(np.uint8)

    def field(self, iid):
        """Read one complete validation or test field and its reference."""
        if iid not in self.heldout:
            raise ValueError(f"Field {iid} is outside the validation and test sets")
        image = np.array(Image.open(self.records[iid]["image"]).convert("RGB"))
        return image, self._mask(iid, image.shape[:2])

    def load(self, iid, labeled=True):
        """Read training data. A mask is available only for a labeled ID."""
        if iid not in self.manifest["splits"]["train"]:
            raise ValueError(f"Field {iid} is outside the training set")
        if labeled and iid not in self.manifest["labeled"]:
            raise ValueError(f"Field {iid} has no training label")
        if iid not in self.images:
            self.images[iid] = np.array(Image.open(self.records[iid]["image"]).convert("RGB"))
        if labeled and iid not in self.masks:
            self.masks[iid] = self._mask(iid, self.images[iid].shape[:2])
        return self.images[iid].copy(), self.masks[iid].copy() if labeled else None

    def crop(self, image, mask):
        image = Image.fromarray(image)
        mask = Image.fromarray(mask) if mask is not None else None
        s = self.size
        if min(image.size) < s:
            pad = (0, 0, max(0, s - image.width), max(0, s - image.height))
            image = ImageOps.expand(image, pad)
            if mask is not None:
                mask = ImageOps.expand(mask, pad, fill=255)
        x = random.randint(0, image.width - s)
        y = random.randint(0, image.height - s)
        box = (x, y, x + s, y + s)
        image = image.crop(box)
        if mask is not None:
            mask = mask.crop(box)
        for axis in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
            if random.random() < 0.5:
                image = image.transpose(axis)
                if mask is not None:
                    mask = mask.transpose(axis)
        return image, mask

    def sample(self, iid, labeled):
        image, mask = self.load(iid, labeled)
        if self.method == "camt":
            from camt_adapter import prepare_train_sample

            sample = prepare_train_sample(image, self.name, mask)
            if labeled:
                item = self.lt(sample)
                return item["image"], item["label"].long()
            item = self.ut(sample)
            return item["image"][0], item["image"][1], item["cutmix"]

        from vendor.unimatch_v2.dataset.transform import blur, normalize, obtain_cutmix_box

        image, mask = self.crop(image, mask)
        if labeled:
            return normalize(image, mask)
        views, boxes = [], []
        for _ in range(2):
            view = image.copy()
            if random.random() < 0.8:
                view = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(view)
            view = transforms.RandomGrayscale(0.2)(view)
            views.append(normalize(blur(view)))
            boxes.append(obtain_cutmix_box(self.size).bool())
        return normalize(image), *views, *boxes

    def batch_at(self, iteration, ssl):
        """Shuffle labeled fields by epoch and sample unlabeled fields with replacement."""
        seed(SEED + iteration)
        ids = self.manifest["labeled"]
        batches = max(1, len(ids) // self.batch)
        epoch, index = divmod(iteration, batches)
        order = random.Random(SEED + epoch).sample(ids, len(ids))
        chosen = order[index * self.batch : (index + 1) * self.batch]
        if len(chosen) < self.batch:
            chosen = random.choices(ids, k=self.batch)
        samples = [self.sample(i, True) for i in chosen]
        batch = tuple(torch.stack(x) for x in zip(*samples))
        if ssl:
            # Keep each ID draw adjacent to its augmentations to preserve the random sequence.
            samples = [
                self.sample(random.choice(self.manifest["unlabeled"]), False)
                for _ in range(self.batch)
            ]
            batch += tuple(torch.stack(x) for x in zip(*samples))
        return batch, epoch
