#!/usr/bin/env python
"""Offline CPU smoke test: one backward step, save/reload, and retrieval."""
from __future__ import print_function

import os
import shutil
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from PIL import Image
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

from dwh.checkpoint import load_weights
from dwh.data import HashDataset
from dwh.engine import DualViewAugment, build_model_and_loss, build_optimizer, evaluate, setup_seed
from dwh.retrieval import extract_codes
import argparse
import torch.nn as nn
import kornia.augmentation as Kg


def _write_split(path, rows):
    with open(path, "w") as handle:
        for rel, labels in rows:
            handle.write("{} {}\n".format(rel, " ".join(str(v) for v in labels)))


def _make_image(path, seed):
    rng = np.random.RandomState(seed)
    array = rng.randint(0, 255, size=(64, 80, 3), dtype=np.uint8)
    Image.fromarray(array, mode="RGB").save(path)


def build_synthetic_dataset(root):
    image_root = os.path.join(root, "images")
    os.makedirs(image_root)
    specs = {
        "train": [("img_{:02d}".format(i), [1, 0] if i < 4 else [0, 1]) for i in range(8)],
        "gallery": [("gal_{:02d}".format(i), [1, 0] if i < 3 else [0, 1]) for i in range(6)],
        "query": [("qry_{:02d}".format(i), [1, 0] if i < 2 else [0, 1]) for i in range(3)],
    }
    lists = {}
    seed = 0
    for split, rows in specs.items():
        for rel, _ in rows:
            _make_image(os.path.join(image_root, rel + ".bmp"), seed)
            seed += 1
        list_path = os.path.join(root, split + ".txt")
        _write_split(list_path, rows)
        lists[split] = list_path
    return image_root, lists


def main():
    torch.set_num_threads(1)
    setup_seed(42)
    device = torch.device("cpu")
    tmp = tempfile.mkdtemp(prefix="dwh_smoke_")
    try:
        image_root, lists = build_synthetic_dataset(tmp)
        args = argparse.Namespace(
            n_bits=16,
            wt_levels="5,4,3,2",
            out_channels=256,
            wm_mid_channels=24,
            temperature=0.5,
            lambda_center=0.1,
            lambda_orthogonal=0.01,
            lambda_brc=0.6,
            lambda_dist=0.1,
            lambda2=0.1,
            lambda_reg=0.6,
            init_lr=7e-4,
            backbone_lr_scale=0.05,
            transformation_scale=0.2,
            batch_size=4,
            num_workers=0,
            image_root=image_root,
            train_list=lists["train"],
            gallery_list=lists["gallery"],
            query_list=lists["query"],
            image_ext=".bmp",
            clahe_clip_limit=1.7,
            clahe_tile_h=12,
            clahe_tile_w=12,
        )
        train_set = HashDataset(
            image_root,
            lists["train"],
            use_clahe=True,
            clahe_clip_limit=1.7,
            clahe_tile_grid=(12, 12),
        )
        gallery_set = HashDataset(image_root, lists["gallery"], use_clahe=False)
        query_set = HashDataset(image_root, lists["query"], use_clahe=False)
        train_loader = DataLoader(train_set, batch_size=4, shuffle=False, drop_last=True, num_workers=0)
        gallery_loader = DataLoader(gallery_set, batch_size=4, shuffle=False, num_workers=0)
        query_loader = DataLoader(query_set, batch_size=4, shuffle=False, num_workers=0)

        model, criterion = build_model_and_loss(args, n_classes=2, device=device)
        optimizer = build_optimizer(model, args)
        scaler = GradScaler(enabled=False)

        images, labels = next(iter(train_loader))
        images = images.to(device).float()
        labels = labels.to(device)
        strong = DualViewAugment(256, 1.0)
        weak = DualViewAugment(256, 0.2)
        crop = nn.Sequential(Kg.CenterCrop(224))
        norm = nn.Sequential(
            Kg.Normalize(
                mean=torch.as_tensor([0.485, 0.456, 0.406]),
                std=torch.as_tensor([0.229, 0.224, 0.225]),
            )
        )
        model.train()
        student = norm(crop(strong(images)))
        teacher = norm(crop(weak(images)))
        hash_t = model(teacher)
        hash_s = model(student)
        loss, components = criterion(hash_s, hash_t, model.hash_head.P, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        optimizer.zero_grad()
        loss.backward()
        grad_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                grad_norm += float(param.grad.detach().abs().sum().item())
        if grad_norm <= 0:
            raise RuntimeError("Backward did not produce gradients")
        optimizer.step()

        ckpt_path = os.path.join(tmp, "smoke.pth")
        torch.save({"model_state_dict": model.state_dict(), "epoch": 1, "max_map": 0.0}, ckpt_path)
        codes_before, _ = extract_codes(model, query_loader, device, n_classes=2)

        reloaded, _ = build_model_and_loss(args, n_classes=2, device=device)
        load_weights(reloaded, ckpt_path, map_location="cpu", strict=True)
        codes_after, _ = extract_codes(reloaded, query_loader, device, n_classes=2)
        if not torch.equal(codes_before, codes_after):
            max_diff = (codes_before - codes_after).abs().max().item()
            if max_diff > 0:
                raise RuntimeError("Reloaded codes differ from saved codes: {}".format(max_diff))

        results = evaluate(reloaded, gallery_loader, query_loader, device, n_classes=2, protocol="both")
        if results["paper"]["ranked_size"] != results["paper"]["gallery_size"] - 1:
            raise RuntimeError("Paper protocol did not apply ranked[:-1]")
        if results["full"]["ranked_size"] != results["full"]["gallery_size"]:
            raise RuntimeError("Full protocol dropped gallery items")
        if not np.isfinite(results["paper"]["mAP"]) or not np.isfinite(results["full"]["mAP"]):
            raise RuntimeError("Non-finite mAP")

        print("SMOKE_OK")
        print("loss={:.6f}".format(float(loss.item())))
        print("grad_l1={:.6f}".format(grad_norm))
        print("paper_mAP={:.6f} ranked_size={}".format(results["paper"]["mAP"], results["paper"]["ranked_size"]))
        print("full_mAP={:.6f} ranked_size={}".format(results["full"]["mAP"], results["full"]["ranked_size"]))
        print("reload_match=1")
        print("device=cpu")
        print("tmpdir={}".format(tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
