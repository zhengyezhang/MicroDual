# MicroDual

Dual-view semi-supervised segmentation of material microstructures with a DINOv2-S/14 encoder and a DPT decoder.

## Quick start

Use Python 3.12. Download [NASA Super1](https://github.com/nasa/pretrained-microscopy-models/tree/main/benchmark_segmentation_data/Super1) and point `--raw` to the extracted `Super1` folder.

```sh
pip install -r requirements.txt
python fetch.py
python prep.py --dataset nasa --raw Super1 --data-root data
python train.py --split splits/nasa.json --out runs/nasa
python predict.py --checkpoint runs/nasa/best.pt --image data/nasa/NASA_001_image.png --out runs/mask.png
```

Training saves the best validation checkpoint, the final checkpoint and test predictions for both. Predicted PNGs contain class indices in the order listed in the split. Use `--device cuda` for GPU training or inference.

## Data and experiments

The splits also cover K439B (`gamma`), [MetalDAM](https://github.com/ari-dasci/OD-MetalDAM), [mixed particles](https://osf.io/f2y8w/) and [316L grain boundaries](https://www.kaggle.com/datasets/peterwarren/voronoi-artificial-grains-gen). Images and reference masks are supplied separately. Only fields listed as `labeled` contribute reference masks to training. See `python prep.py --help` for folder layouts.

- `train.py --ablation` selects `no_cutmix`, `shared_view`, `all_pixels` or `student_targets`.
- For comparison models, install `requirements-extra.txt` and run `python fetch.py --all`. See `train.py --help` and `classical.py --help`.
- `diagnostics.py` measures teacher coverage and tests appearance changes. `plot.py` compares predictions and errors in a field or a crop.

```sh
python -m analysis.metrics --split splits/nasa.json --predictions runs/nasa/best/predictions --out runs/nasa/metrics
python -m unittest discover -s tests
```

For K439B, use `analysis.k439b` for precipitate measurements, `analysis.compare` for paired results and `analysis.teacher` for confidence near interfaces. The field groups were reconstructed from image overlap. Number density and gap estimates use a reconstructed central window.

## Acknowledgments

MicroDual uses [DINOv2](https://github.com/facebookresearch/dinov2) and the weak-to-strong training scheme and complementary channel masking of [UniMatch V2](https://github.com/LiheYoung/UniMatch-V2). The [CA-MT](https://github.com/Cccoral/CA-MT) comparison uses the authors’ implementation. External code, weights and data remain subject to their original terms.
