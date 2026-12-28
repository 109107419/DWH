# DWH

PyTorch implementation of **Deep Wavelet Hash for Forward-Looking Sonar Image Retrieval** by Shishi Qiao, Fengqi Chen, Shixian Li, and Haiyong Zheng.

DWH encodes forward-looking sonar images as compact binary codes for fast retrieval. Frequency-Guided Spatial Fusion (FGSF) uses image-wide subband energies and local Haar responses to predict two independent spatial gates for stage 3 and stage 4 of WTConvNeXt-Tiny.

## Model

- Backbone: WTConvNeXt-Tiny, depths `(3, 3, 9, 3)`, wavelet levels `(5, 4, 3, 2)`
- DAP: CLAHE is applied in the training loader only (`clip=1.7`, tile `12x12`)
- Dual views: weak teacher view and strong student view share one network
- Fusion: FGSF on stage-3 / stage-4 features, then CBAM
- Hash head: linear projection, LayerNorm, `tanh`
- Loss: `improved_csq`
- Optimizer: Adam with `weight_decay=1e-5`, backbone
  learning rate `0.05 * init_lr`, hash-head learning rate `init_lr`
- Supported hash lengths: 16 / 32 / 48 / 64
- Supported dataset layouts: UATD (10 classes) and PengCheng (8 classes)

The original `improved_csq` module owns CSQ class-center parameters. Those
centers are not placed in the optimizer parameter groups, matching the
training code used for the paper run.

## Install

```bash
pip install -r requirements.txt
```

No dataset, pretrained file, or checkpoint is downloaded by these scripts.

## Data layout

Pass custom paths. Split files are plain text, one sample per line:

```text
relative/path_without_extension  y1 y2 ... yC
```

Images are read from `image_root / (relative/path + image_ext)`. The default
suffix is `.bmp`.

Example:

```text
UATD_Training/images/03421 1 0 1 0 0 0 0 0 0 0
PENGCHENG_Training/image/log_2021-03-15-100239_annotaion_48 0 0 0 1 0 0 0 0
```

Provide three lists: training, gallery, and query.

## Train

```bash
python train.py \
  --config configs/dwh_default.json \
  --dataset UATD \
  --image_root /path/to/UATD \
  --train_list /path/to/UATD_Train.txt \
  --gallery_list /path/to/UATD_DB.txt \
  --query_list /path/to/UATD_Query.txt \
  --n_bits 48 \
  --output_dir ./outputs/uatd_48 \
  --device cuda
```

Optional initialization:

```bash
--pretrained /path/to/WTConvNeXt_tiny_weights.pth
--resume /path/to/dwh_checkpoint.pth
```

If `--pretrained` is omitted, the backbone starts from random initialization.
The original paper 48-bit run continued from a prior checkpoint.
That starting point is not included here. PengCheng uses the same command with
`--dataset PengCheng` and 8-label split files. Change `--n_bits` to 16, 32, 48,
or 64.

Default hyperparameters follow the UATD 48-bit DWH run: `init_lr=7e-4`,
`batch_size=64`, gradient accumulation 2, 150 epochs, evaluation every 5
epochs. Checkpoints store the best query-set mAP under the selected
evaluation protocol.

## Evaluate

```bash
python test.py \
  --dataset UATD \
  --image_root /path/to/UATD \
  --gallery_list /path/to/UATD_DB.txt \
  --query_list /path/to/UATD_Query.txt \
  --n_bits 48 \
  --checkpoint ./outputs/uatd_48/best.pth \
  --eval_protocol both \
  --device cuda
```

Gallery and query loaders do **not** apply CLAHE. Images are resized to 256,
center-cropped to 224, and ImageNet-normalized. Codes are binarized with
`sign`. Two samples are relevant when the label dot product is greater than 0.

### Evaluation protocols

| Flag | Ranking rule | Meaning |
|---|---|---|
| `--eval_protocol paper` | `ranked[:-1]` after Hamming sort | Original `Top_N=-1` compatibility mode used by the paper run |
| `--eval_protocol full` | entire gallery | Standard full-gallery mAP |
| `--eval_protocol both` | both of the above | Prints both numbers |

The default is `paper`. The two protocols are reported separately and are
not interchangeable.

`test.py` also accepts original Sequential / DataParallel checkpoints whose
keys look like `module.0.backbone...` and `module.1.Hash...`.

## Smoke test

The smoke test builds a tiny synthetic set, runs one CPU forward/backward
step, saves and reloads a checkpoint, and evaluates both retrieval protocols.
It writes only to a temporary directory.

```bash
python smoke_test.py
```

## Upstream

- WTConv: https://github.com/BGU-CS-VIL/WTConv
- Deep Hash Distillation: https://github.com/youngkyunJang/Deep-Hash-Distillation

## Reproducibility

- This repository does not ship weights, split lists, or images.
- Query-set mAP was used for checkpoint selection in the original run.
- See `NOTICE` and `third_party/` for upstream sources and license texts.
