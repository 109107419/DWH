"""Training and evaluation helpers for DWH."""
import json
import os
import random

import kornia.augmentation as Kg
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .checkpoint import load_pretrained_backbone, load_weights
from .data import HashDataset, infer_num_classes
from .loss import ImprovedCSQHashLoss
from .models import DWHNet
from .retrieval import run_retrieval


DATASET_CLASSES = {"UATD": 10, "PengCheng": 8, "pengcheng": 8, "PENGCHENG": 8}


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def resolve_device(device_name):
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_wt_levels(text):
    levels = tuple(int(v.strip()) for v in text.split(","))
    if len(levels) != 4:
        raise ValueError("wt_levels must contain 4 integers, got {}".format(text))
    return levels


class DualViewAugment(nn.Module):
    def __init__(self, org_size, strength):
        super(DualViewAugment, self).__init__()
        self.aug = nn.Sequential(
            Kg.RandomResizedCrop(size=(org_size, org_size), p=1.0 * strength),
            Kg.RandomHorizontalFlip(p=0.5 * strength),
            Kg.ColorJitter(brightness=0.4, contrast=0.8, saturation=0.8, hue=0.2, p=0.8 * strength),
            Kg.RandomGrayscale(p=0.2 * strength),
        )

    def forward(self, x):
        return self.aug(x)


def build_loaders(args, n_classes, train=True):
    train_loader = None
    if train:
        train_set = HashDataset(
            args.image_root,
            args.train_list,
            image_ext=args.image_ext,
            use_clahe=True,
            clahe_clip_limit=args.clahe_clip_limit,
            clahe_tile_grid=(args.clahe_tile_h, args.clahe_tile_w),
        )
        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=args.num_workers,
        )
    gallery_set = HashDataset(args.image_root, args.gallery_list, image_ext=args.image_ext, use_clahe=False)
    query_set = HashDataset(args.image_root, args.query_list, image_ext=args.image_ext, use_clahe=False)
    gallery_loader = DataLoader(gallery_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    query_loader = DataLoader(query_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    return train_loader, gallery_loader, query_loader


def build_model_and_loss(args, n_classes, device):
    model = DWHNet(
        n_bits=args.n_bits,
        n_classes=n_classes,
        wt_levels=parse_wt_levels(args.wt_levels),
        out_channels=args.out_channels,
        wm_mid_channels=args.wm_mid_channels,
    ).to(device)
    criterion = ImprovedCSQHashLoss(
        hash_bits=args.n_bits,
        num_classes=n_classes,
        temperature=args.temperature,
        lambda_center=args.lambda_center,
        lambda_orthogonal=args.lambda_orthogonal,
        lambda_brc=args.lambda_brc,
        lambda_dist=args.lambda_dist,
        lambda2=args.lambda2,
        lambda_reg=args.lambda_reg,
    ).to(device)
    return model, criterion


def build_optimizer(model, args):
    params = [
        {"params": model.backbone_parameters(), "lr": args.backbone_lr_scale * args.init_lr},
        {"params": model.hash_parameters()},
    ]
    return torch.optim.Adam(params, lr=args.init_lr, weight_decay=10e-6)


def save_checkpoint(path, epoch, model, optimizer, scheduler, max_map):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "max_map": max_map,
        },
        path,
    )


def train_one_epoch(model, criterion, loader, optimizer, scaler, device, args, epoch):
    model.train()
    strong = DualViewAugment(256, 1.0).to(device)
    weak = DualViewAugment(256, args.transformation_scale).to(device)
    crop = nn.Sequential(Kg.CenterCrop(224)).to(device)
    norm = nn.Sequential(
        Kg.Normalize(
            mean=torch.as_tensor([0.485, 0.456, 0.406], device=device),
            std=torch.as_tensor([0.229, 0.224, 0.225], device=device),
        )
    ).to(device)
    use_amp = device.type == "cuda"
    optimizer.zero_grad()
    totals = []
    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True).float()
        labels = labels.to(device, non_blocking=True)
        student = norm(crop(strong(images)))
        teacher = norm(crop(weak(images)))
        if use_amp:
            with autocast(enabled=True):
                hash_t = model(teacher)
                hash_s = model(student)
                loss, components = criterion(hash_s, hash_t, model.hash_head.P, labels)
        else:
            hash_t = model(teacher)
            hash_s = model(student)
            loss, components = criterion(hash_s, hash_t, model.hash_head.P, labels)
        if not torch.isfinite(loss):
            continue
        scaler.scale(loss).backward()
        if (step + 1) % args.grad_accum == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        totals.append(components)
        if args.max_steps > 0 and (step + 1) >= args.max_steps:
            break
    if not totals:
        raise RuntimeError("No valid training step was completed")
    mean_total = float(np.mean([item["total"] for item in totals]))
    return mean_total, totals[-1]


def evaluate(model, gallery_loader, query_loader, device, n_classes, protocol):
    protocols = ["paper", "full"] if protocol == "both" else [protocol]
    results = {}
    for name in protocols:
        results[name] = run_retrieval(model, gallery_loader, query_loader, device, n_classes, protocol=name)
    return results


def prepare_runtime(args):
    setup_seed(args.seed)
    device = resolve_device(args.device)
    n_classes = args.num_classes
    if n_classes is None:
        if args.dataset in DATASET_CLASSES:
            n_classes = DATASET_CLASSES[args.dataset]
        else:
            n_classes = infer_num_classes(args.train_list or args.gallery_list)
    return device, n_classes


def run_train(args):
    os.makedirs(args.output_dir, exist_ok=True)
    device, n_classes = prepare_runtime(args)
    train_loader, gallery_loader, query_loader = build_loaders(args, n_classes, train=True)
    model, criterion = build_model_and_loss(args, n_classes, device)
    if args.pretrained:
        report = load_pretrained_backbone(model, args.pretrained, map_location="cpu")
        print("Loaded pretrained backbone: matched={}, skipped={}".format(report["loaded"], report["skipped"]))
    if args.resume:
        load_weights(model, args.resume, map_location=device, strict=True)
        print("Resumed weights from {}".format(args.resume))
    optimizer = build_optimizer(model, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(len(train_loader), 1), eta_min=0, last_epoch=-1)
    scaler = GradScaler(enabled=(device.type == "cuda"))
    best_map = 0.0
    history_path = os.path.join(args.output_dir, "map_record.txt")
    for epoch in range(args.max_epoch):
        mean_loss, last = train_one_epoch(model, criterion, train_loader, optimizer, scaler, device, args, epoch)
        print(
            "Epoch {} loss={:.4f} proxy={:.4f} distill={:.4f} bce={:.4f} center={:.4f} orth={:.4f} quant={:.4f}".format(
                epoch + 1,
                mean_loss,
                last["proxy"],
                last["distill"],
                last["bce"],
                last["center"],
                last["orthogonal"],
                last["quantization"],
            )
        )
        if epoch >= args.warm_up:
            scheduler.step()
        save_checkpoint(
            os.path.join(args.output_dir, "latest.pth"),
            epoch + 1,
            model,
            optimizer,
            scheduler,
            best_map,
        )
        if (epoch + 1) % args.eval_epoch == 0 and (epoch + 1) >= args.eval_init:
            results = evaluate(model, gallery_loader, query_loader, device, n_classes, args.eval_protocol)
            paper_map = results.get("paper", results.get(args.eval_protocol, {})).get("mAP")
            current = paper_map if paper_map is not None else list(results.values())[0]["mAP"]
            print("Eval:", json.dumps(results, indent=2))
            with open(history_path, "a") as handle:
                handle.write("Epoch {}: Current_mAP {:.4f}, Best_mAP {:.4f}\n".format(epoch + 1, current, best_map))
            if current > best_map:
                best_map = current
                save_checkpoint(
                    os.path.join(args.output_dir, "best.pth"),
                    epoch + 1,
                    model,
                    optimizer,
                    scheduler,
                    best_map,
                )
    return best_map


def run_eval(args):
    device, n_classes = prepare_runtime(args)
    _, gallery_loader, query_loader = build_loaders(args, n_classes, train=False)
    model, _ = build_model_and_loss(args, n_classes, device)
    if not args.checkpoint:
        raise ValueError("--checkpoint is required for evaluation")
    load_weights(model, args.checkpoint, map_location=device, strict=True)
    results = evaluate(model, gallery_loader, query_loader, device, n_classes, args.eval_protocol)
    print(json.dumps(results, indent=2))
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "eval.json"), "w") as handle:
            json.dump(results, handle, indent=2)
    return results
