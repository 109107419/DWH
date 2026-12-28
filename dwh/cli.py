"""Shared command-line options for train / test."""
import argparse
import json
import os


DEFAULTS = {
    "dataset": "UATD",
    "image_root": "",
    "train_list": "",
    "gallery_list": "",
    "query_list": "",
    "image_ext": ".bmp",
    "num_classes": None,
    "n_bits": 48,
    "batch_size": 64,
    "num_workers": 0,
    "init_lr": 7e-4,
    "backbone_lr_scale": 0.05,
    "warm_up": 10,
    "max_epoch": 150,
    "eval_epoch": 5,
    "eval_init": 4,
    "grad_accum": 2,
    "seed": 42,
    "wt_levels": "5,4,3,2",
    "out_channels": 256,
    "wm_mid_channels": 24,
    "clahe_clip_limit": 1.7,
    "clahe_tile_h": 12,
    "clahe_tile_w": 12,
    "transformation_scale": 0.2,
    "lambda_dist": 0.1,
    "lambda2": 0.1,
    "lambda_center": 0.1,
    "lambda_orthogonal": 0.01,
    "lambda_brc": 0.6,
    "lambda_reg": 0.6,
    "temperature": 0.5,
    "eval_protocol": "paper",
    "device": "auto",
    "output_dir": "./outputs",
    "pretrained": "",
    "resume": "",
    "checkpoint": "",
    "max_steps": 0,
}


def add_common_args(parser):
    parser.add_argument("--config", default="", help="Optional JSON config. CLI flags override config values.")
    parser.add_argument("--dataset", default=None, choices=["UATD", "PengCheng", "pengcheng", "PENGCHENG"])
    parser.add_argument("--image_root", default=None, help="Root directory of dataset images.")
    parser.add_argument("--train_list", default=None, help="Training split file.")
    parser.add_argument("--gallery_list", default=None, help="Gallery / database split file.")
    parser.add_argument("--query_list", default=None, help="Query split file.")
    parser.add_argument("--image_ext", default=None, help="Image suffix appended to split IDs, default .bmp.")
    parser.add_argument("--num_classes", default=None, type=int)
    parser.add_argument("--n_bits", default=None, type=int, choices=[16, 32, 48, 64])
    parser.add_argument("--batch_size", default=None, type=int)
    parser.add_argument("--num_workers", default=None, type=int)
    parser.add_argument("--init_lr", default=None, type=float)
    parser.add_argument("--backbone_lr_scale", default=None, type=float)
    parser.add_argument("--warm_up", default=None, type=int)
    parser.add_argument("--max_epoch", default=None, type=int)
    parser.add_argument("--eval_epoch", default=None, type=int)
    parser.add_argument("--eval_init", default=None, type=int)
    parser.add_argument("--grad_accum", default=None, type=int)
    parser.add_argument("--seed", default=None, type=int)
    parser.add_argument("--wt_levels", default=None)
    parser.add_argument("--out_channels", default=None, type=int)
    parser.add_argument("--wm_mid_channels", default=None, type=int)
    parser.add_argument("--clahe_clip_limit", default=None, type=float)
    parser.add_argument("--clahe_tile_h", default=None, type=int)
    parser.add_argument("--clahe_tile_w", default=None, type=int)
    parser.add_argument("--transformation_scale", default=None, type=float)
    parser.add_argument("--lambda_dist", default=None, type=float)
    parser.add_argument("--lambda2", default=None, type=float)
    parser.add_argument("--lambda_center", default=None, type=float)
    parser.add_argument("--lambda_orthogonal", default=None, type=float)
    parser.add_argument("--lambda_brc", default=None, type=float)
    parser.add_argument("--lambda_reg", default=None, type=float)
    parser.add_argument("--temperature", default=None, type=float)
    parser.add_argument(
        "--eval_protocol",
        default=None,
        choices=["paper", "full", "both"],
        help="paper keeps the original ranked[:-1] rule; full uses the whole gallery.",
    )
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--pretrained", default=None, help="Optional WTConvNeXt-Tiny initialization.")
    parser.add_argument("--resume", default=None, help="Optional DWH checkpoint used as initialization.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint for evaluation.")
    parser.add_argument("--max_steps", default=None, type=int, help="If >0, stop each epoch after this many steps.")
    return parser


def _load_config(path):
    if not path:
        return {}
    with open(path, "r") as handle:
        return json.load(handle)


def parse_args(argv=None, require_train=True):
    parser = argparse.ArgumentParser(description="DWH training / evaluation")
    add_common_args(parser)
    cli = parser.parse_args(argv)
    values = dict(DEFAULTS)
    if cli.config:
        values.update(_load_config(cli.config))
    for key, value in vars(cli).items():
        if key == "config":
            continue
        if value is not None:
            values[key] = value
    args = argparse.Namespace(**values)
    args.config = cli.config
    if not args.image_root or not args.gallery_list or not args.query_list:
        raise ValueError("--image_root, --gallery_list and --query_list are required")
    if require_train and not args.train_list:
        raise ValueError("--train_list is required for training")
    if args.n_bits not in (16, 32, 48, 64):
        raise ValueError("n_bits must be one of 16, 32, 48, 64")
    if args.pretrained == "":
        args.pretrained = None
    if args.resume == "":
        args.resume = None
    if args.checkpoint == "":
        args.checkpoint = None
    return args
