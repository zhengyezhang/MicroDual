"""Fetch pinned model components and pretrained encoders."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
UNI = "https://raw.githubusercontent.com/LiheYoung/UniMatch-V2/c05643fa559bae5996b2d07d6345f47667bf4405/"
MIT = "https://huggingface.co/nvidia/mit-b2/resolve/3bb39e8739149c3777d0325349b2a6c32c6413db/"
ENCODERS = {
    "microdual": {
        "dinov2_vits14_pretrain.pth": (
            "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
            "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
        ),
    },
    "micronet": {
        "micronet_b1.pth": (
            "https://huggingface.co/jstuckner/microscopy-efficientnet-b1-imagenet-micronet/"
            "resolve/cef439a8fd4d6cb3a00abe92ff949b2bfc208a2c/"
            "efficientnet-b1_imagenet-micronet_weights.pth",
            "ac29dac34213160a0273b9eee81346723ea68f6af66bedba00746dff4f3187ec",
        ),
    },
    "segformer": {
        "mit_b2/config.json": (
            MIT + "config.json",
            "d9a879499e7d73e2b33af0638cee320b1070c8f0dadb620eac8907df3d18caa9",
        ),
        "mit_b2/pytorch_model.bin": (
            MIT + "pytorch_model.bin",
            "4500b5665471b593e6757e15bcca5034f433fe3902fe8ec2b7230774a57f264f",
        ),
    },
}
SOURCES = {
    "dataset/transform.py": "91b1f7f859b014bee7c2fb3aeeffc38a884de793e3e244501f89a5b1fd64dcb5",
    "model/backbone/dinov2.py": "91c3221a32c025875e937f9924ab11c2248c483de56eec1e971f4e278c7f087b",
    "model/backbone/dinov2_layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
    "model/backbone/dinov2_layers/attention.py": "0d2410ce8b8b4499a6b0cdab939ae2bceab8971efd8660d999b0f3088f28cbf7",
    "model/backbone/dinov2_layers/block.py": "093266ea08084c7cce7b8ddd779ecfaaa13055735faa8a7d68b5924f385b395b",
    "model/backbone/dinov2_layers/drop_path.py": "949100aac4d9c19c9d65319dbd362886c5d46a72d7586ba4fd500e9f1d51570c",
    "model/backbone/dinov2_layers/layer_scale.py": "356817b5d1390737128cbcc03a5333fd3060b73beae478772282ccb851d0ef85",
    "model/backbone/dinov2_layers/mlp.py": "c18c5b3f021408597a473bb710070ec3fb3b39f5a2e42e88ae83ced425a608b5",
    "model/backbone/dinov2_layers/patch_embed.py": "b3f82e19926c9cfb63f10136aca5e8a723bde1ad62dae1d04f90d405f9439baf",
    "model/backbone/dinov2_layers/swiglu_ffn.py": "df81d9901240214edc1831ce1b77558dcd6227b29a2f000fc5f546df55d2d09a",
    "model/semseg/dpt.py": "b5ca5882265db9d6bc21cacbe587d615b37bff7ac75b3b58e236b276736817ff",
    "model/util/blocks.py": "474f0daa44c9ec9f483e03ca0cbb8b7874389c45b781337a5a8c44dc6d979149",
}


def get(url, target, checksum):
    existing = target.is_file()
    if existing:
        data = target.read_bytes()
    else:
        print("Fetching", target.relative_to(ROOT), flush=True)
        try:
            with urlopen(url, timeout=90) as response:
                data = response.read()
        except OSError as exc:
            if target.suffix != ".py":
                raise SystemExit(
                    f"Download failed ({exc}). Save {url} as {target.relative_to(ROOT)} "
                    "and rerun this command to verify the checksum."
                ) from exc
            raise
    if target.suffix == ".py":
        data = data.replace(b"\r\n", b"\n")
    if not existing and target.name == "dpt.py":
        # Keep channel masks on the input device and materialize the feature grid.
        data = data.replace(b".cuda() * 2.0", b".to(x.device) * 2.0")
        data = data.replace(
            b"x.shape[-1], patch_h, patch_w))", b"x.shape[-1], patch_h, patch_w)).contiguous()"
        )
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"SHA-256 mismatch for {target.name}")
    if not existing:
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Include comparison models")
    parser.add_argument("--source-only", action="store_true", help="Skip pretrained weights")
    args = parser.parse_args()
    for name, digest in SOURCES.items():
        get(UNI + name, ROOT / "vendor/unimatch_v2" / name, digest)
    if args.all:
        from camt_adapter import COMMIT, SOURCE_HASHES

        base = f"https://raw.githubusercontent.com/Cccoral/CA-MT/{COMMIT}/"
        for name, digest in SOURCE_HASHES.items():
            get(base + name, ROOT / "vendor/camt" / name, digest)
    if not args.source_only:
        for family in ENCODERS if args.all else ["microdual"]:
            for name, (url, digest) in ENCODERS[family].items():
                get(url, ROOT / "weights" / name, digest)


if __name__ == "__main__":
    main()
