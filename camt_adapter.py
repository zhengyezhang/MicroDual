"""CA-MT training with the upstream transforms, pseudo-labels, and EMA update."""

import ast
import copy
import hashlib
import importlib.util
import random
from pathlib import Path
from types import SimpleNamespace


COMMIT = "4ad066348ae52ae1c4bdbad594dd040a115fc779"
REPOSITORY = "https://github.com/Cccoral/CA-MT"
SOURCE_HASHES = {
    "code/dataloaders/adaptive_augs.py": "c1e124b92cc07b233cf4b26e191a1c2ff1c68563c05d5c01ed354c85c38cac21",
    "code/dataloaders/metal_datasets.py": "ce587924680256491aa2ea64d28c22b99c5737f01d7b3e6e73e4a81ff0c2d351",
    "code/dataloaders/transform.py": "3585613d423e6558f95a162d89fed0e675822da2c22e0a854e01d77ac04c55b1",
    "code/networks/unet.py": "27c9702e2561cf06bc40d4b06038944cfc1e9afe15c8994b7879b2e8e81a4682",
    "code/train.py": "0c6f9764bd159742d4c4f0e14a682ebd7fa32c1f53f53dfea068fe9d7032cccb",
    "code/utils/generate_pseudo.py": "6eaed41eb3d00a53e89c1ff1477bd1c87089bb250dd0475a5f8af74784d90b74",
    "code/utils/losses.py": "577721ec2b7d3c60984663e0ff03efd5c457fcdf1dd4ed1116ece8a0e6fd1fa1",
    "code/utils/ramps.py": "adc83687b1ed082aff2b5e7d64ae0b208b7a14c591abb25d0cd4a74958bd243d",
}


def source_file(source_root, relative):
    path = Path(source_root) / relative
    if (
        hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        != SOURCE_HASHES[relative]
    ):
        raise ValueError(f"Expected CA-MT {COMMIT} at {path}")
    return path


def _module(source_root, relative):
    path = source_file(source_root, relative)
    spec = importlib.util.spec_from_file_location("_camt_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _definitions(source_root, relative, names, namespace):
    """Load exact author definitions without executing the training script."""
    path = source_file(source_root, relative)
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    if {node.name for node in nodes} != set(names):
        raise ValueError(f"Missing author definition in {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


def build_student(source_root, num_classes, *, device):
    return (
        _module(source_root, "code/networks/unet.py")
        .UNet(in_chns=3, class_num=num_classes)
        .to(device)
    )


def make_train_transforms(source_root):
    """Native random flip/crop and strong color/grayscale/blur/CutMix transforms."""
    import cv2
    import numpy as np
    import torch
    from torchvision import transforms

    transform = _module(source_root, "code/dataloaders/transform.py")
    names = [
        "random_flip",
        "random_flip_unlabeled",
        "rand_crop",
        "rand_crop_unlabeled",
        "RandomGenerator",
    ]
    namespace = dict(
        torch=torch,
        np=np,
        cv2=cv2,
        random=random,
        transforms=transforms,
        deepcopy=copy.deepcopy,
        blur=transform.blur,
        obtain_cutmix_box=transform.obtain_cutmix_box,
    )
    native = _definitions(source_root, "code/dataloaders/metal_datasets.py", names, namespace)
    return (
        native.RandomGenerator([320, 320], "labeled"),
        native.RandomGenerator([320, 320], "unlabeled"),
    )


def prepare_train_sample(image_rgb, dataset_id, mask=None):
    """Input decoded uint8 RGB; preserve native BGR and MetalDAM half resolution.

    Call with mask=None for every unlabeled image. Do not open its mask first.
    """
    import cv2

    image = image_rgb[..., ::-1].copy()
    if dataset_id == "metaldam":
        size = (image.shape[1] // 2, image.shape[0] // 2)
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        if mask is not None:
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    if min(image.shape[:2]) < 320:
        raise ValueError("Native CA-MT crop requires image dimensions of at least 320 pixels")
    sample = {"image": image}
    if mask is not None:
        sample["label"] = mask
    return sample


class CAMT:
    """Author loss/teacher components; caller owns backward, optimizer, and I/O."""

    def __init__(self, source_root, num_classes, *, device):
        import torch

        self.student = build_student(source_root, num_classes, device=device)
        # Author factory builds the teacher separately; no student-state copy.
        self.teacher = (
            _module(source_root, "code/networks/unet.py")
            .UNet(in_chns=3, class_num=num_classes)
            .to(device)
        )
        for parameter in self.teacher.parameters():
            parameter.detach_()
        self.teacher.train()
        self.pseudo = _module(source_root, "code/utils/generate_pseudo.py")
        self.augment = _module(source_root, "code/dataloaders/adaptive_augs.py").CDAC(num_classes)
        ramps = _module(source_root, "code/utils/ramps.py")
        self.weight_fn = _definitions(
            source_root, "code/utils/losses.py", ["get_current_unlabel_weight"], {"ramps": ramps}
        ).get_current_unlabel_weight
        self.ema_fn = _definitions(
            source_root, "code/train.py", ["update_model_ema"], {}
        ).update_model_ema
        self.num_classes = num_classes
        self.thresholds = torch.full((num_classes,), 0.5, dtype=torch.float32, device=device)
        self.confidence_sum = torch.zeros(num_classes, dtype=torch.float32, device=device)
        self.count_per_class = torch.zeros(num_classes, dtype=torch.float32, device=device)

    def loss(
        self, image_l, target_l, image_u_weak, image_u_strong, cutmix_box, *, iteration, epoch
    ):
        import torch
        import torch.nn.functional as F

        if image_l.shape[0] != 4 or image_u_weak.shape[0] != 4:
            raise ValueError("Native CDAC requires matched labeled/unlabeled batches of four")
        self.teacher.train()  # Teacher dropout and BN behavior retained.
        with torch.no_grad():
            probability = self.teacher(image_u_weak).softmax(dim=1)
            confidence, pseudo_mask = probability.max(dim=1)
        global_confidence = self.augment.get_global_image_confidence(probability, confidence)
        strong_mixed, _, target_mixed = self.augment.image_cutmix_under_condidence_filtering(
            image_u_strong,
            image_u_weak,
            image_l,
            target_l,
            pseudo_mask,
            cutmix_box,
            global_confidence,
        )
        class_confidence = self.pseudo.cls_average_confidence(
            confidence, pseudo_mask, self.num_classes, self.confidence_sum, self.count_per_class
        )
        self.thresholds = self.pseudo.adjust_thresholds(
            self.thresholds, class_confidence, iteration / 2000, [0.8, 0.4]
        )
        threshold_map = self.thresholds.index_select(0, pseudo_mask.reshape(-1)).reshape(
            pseudo_mask.shape
        )
        indicator = confidence > threshold_map  # Before CutMix, exactly as released.
        self.student.train()
        outputs = self.student(torch.cat([image_l, strong_mixed], dim=0))
        prediction_l, prediction_u = outputs.split([4, 4])
        loss_l = F.cross_entropy(prediction_l, target_l.long(), ignore_index=255)
        loss_u = (
            F.cross_entropy(prediction_u, target_mixed, reduction="none", ignore_index=255)
            * indicator
        ).mean()
        weight = self.weight_fn(epoch, SimpleNamespace(consistency=1.0, consistency_rampup=2000.0))
        return {
            "loss": loss_l + weight * loss_u,
            "labeled_loss": loss_l,
            "unlabeled_loss": loss_u,
            "unlabeled_weight": weight,
            "accepted_fraction": indicator.float().mean().detach(),
        }

    def after_optimizer_step(self):
        self.ema_fn(self.student, self.teacher, 0.99)
