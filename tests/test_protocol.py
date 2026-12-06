"""Offline regression tests using synthetic fields and logits."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import Inputs
from evaluate import evaluate, positions, predict
from train import ssl_loss


class Scorer(torch.nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(scale))
        self.calls = []

    def forward(self, x, comp_drop=False):
        self.calls.append((self.training, torch.is_grad_enabled(), comp_drop))
        score = x[:, :1] * self.scale
        return torch.cat([torch.zeros_like(score), score], dim=1)


class ProtocolTests(unittest.TestCase):
    def test_roles_and_pooled_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "split.json"
            manifest = {
                "dataset": "example",
                "classes": ["a", "b", "absent"],
                "splits": {"train": ["l", "u"], "val": ["v"], "test": ["p", "q"]},
                "labeled": ["l"],
                "unlabeled": ["u"],
                "records": [
                    {"id": key, "image": "image.png", "mask": key + ".png"} for key in "luvpq"
                ],
            }
            Image.new("RGB", (3, 1)).save(root / "image.png")
            for key, labels in {"l": [0, 1, 0], "p": [0, 0, 0], "q": [1, 255, 255]}.items():
                Image.fromarray(np.array([labels], np.uint8)).save(root / (key + ".png"))
            split.write_text(json.dumps(manifest))
            inputs = Inputs(split, data_root=root)
            self.assertEqual(inputs.load("l")[1].tolist(), [[0, 1, 0]])
            self.assertIsNone(inputs.load("u", labeled=False)[1])
            for key in "uvp":
                with self.assertRaises(ValueError):
                    inputs.load(key)
            with self.assertRaises(ValueError):
                inputs.field("l")

            # Uniform scores predict class zero. The two fields have 3 and 1 valid pixels.
            model = torch.nn.Conv2d(3, 3, 1, bias=False)
            torch.nn.init.zeros_(model.weight)
            result = evaluate(model, inputs, "test", "cpu")
            self.assertEqual(result["IoU"], [0.75, 0.0, None])
            self.assertEqual(result["mIoU"], 0.375)
            self.assertAlmostEqual(result["macro_Dice"], 3 / 7)

            manifest["splits"]["val"].append("u")
            split.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                Inputs(split, data_root=root)

    def test_branch_losses_and_gradients(self):
        def field(values):
            return torch.tensor(values, dtype=torch.float32).reshape(2, 1, 1, 2)

        strong = field([1, 2, 3, 4])
        weak = field([4, -3, 2.8, -4])  # Only the third confidence is below 0.95.
        batch = (
            torch.ones_like(weak),
            field([1, 1, 255, 255])[:, 0].long(),
            weak,
            strong,
            -strong,
            field([1, 0, 0, 0])[:, 0].bool(),
            field([0, 1, 1, 0])[:, 0].bool(),
        )
        # Binary CE is softplus(score) for target 0 and softplus(-score) for target 1.
        # List signed scores only for accepted pixels, after applying each donor box.
        full = [-2, -4, -1, 4, -1, 4]
        cases = {
            "none": full,
            "no_cutmix": [1, -2, -4, -1, 2, 4],
            "shared_view": [-2, -4, -2, -4],
            "all_pixels": full + [3, 3],
            "student_targets": [-x for x in full],
        }
        for mode, signed in cases.items():
            with self.subTest(mode=mode):
                student, teacher = Scorer(), Scorer(-1.0).eval()
                stat = ssl_loss(student, teacher, batch, mode)
                weight = torch.tensor(1.0, requires_grad=True)
                expected = (
                    F.softplus(-weight) / 2 + F.softplus(weight * torch.tensor(signed)).sum() / 16
                )
                expected.backward()
                torch.testing.assert_close(stat["loss"], expected.detach())
                torch.testing.assert_close(student.scale.grad, weight.grad)
                self.assertEqual(
                    float(stat["accepted_fraction"]), 1 if mode == "all_pixels" else 0.75
                )
                self.assertIsNone(teacher.scale.grad)
                self.assertEqual(student.calls[-2:], [(True, True, False), (True, True, True)])
                target_calls = student.calls[:-2] if mode == "student_targets" else teacher.calls
                self.assertEqual(target_calls, [(False, False, False)])

    def test_window_coverage_and_probability_average(self):
        self.assertEqual(positions(1000, 392, 294), [0, 294, 588, 608])
        self.assertEqual(positions(686, 392, 294), [0, 294])

        class WindowModel(torch.nn.Module):
            def forward(self, x):
                z = torch.zeros_like(x[:, :1])
                return torch.cat([z, z + (4 if x[0, 0, 0, 0] > 0 else 0)], dim=1)

        image = np.zeros((103, 500, 3), np.uint8)
        image[:, 108:] = 255
        p = predict(WindowModel(), image, "microdual", 2, "cpu")
        right = 1 / (1 + np.exp(-4))
        self.assertEqual(p.shape, (2, 103, 500))
        np.testing.assert_allclose(p.sum(axis=0), 1)
        np.testing.assert_allclose(p[1, :, :108], 0.5)
        np.testing.assert_allclose(p[1, :, 108:392], (0.5 + right) / 2)
        np.testing.assert_allclose(p[1, :, 392:], right)


if __name__ == "__main__":
    unittest.main()
