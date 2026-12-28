"""Checkpoint helpers, including the original Sequential / DataParallel layout."""
import torch


def _strip_prefix(key, prefix):
    if key.startswith(prefix):
        return key[len(prefix) :]
    return key


def remap_state_dict(state_dict):
    """Map original `module.0.*` / `0.*` keys onto DWHNet names."""
    remapped = {}
    for key, value in state_dict.items():
        key = _strip_prefix(key, "module.")
        if key.startswith("0.backbone."):
            key = "encoder.backbone." + key[len("0.backbone.") :]
        elif key.startswith("0.fusion."):
            key = "encoder.fusion." + key[len("0.fusion.") :]
        elif key.startswith("0.global_pool."):
            key = "encoder.global_pool." + key[len("0.global_pool.") :]
        elif key.startswith("1."):
            key = "hash_head." + key[len("1.") :]
        remapped[key] = value
    return remapped


def inspect_state_dict(model, state_dict):
    """Compare a remapped checkpoint against the live model without skipping layers."""
    target = model.state_dict()
    missing = []
    unexpected = []
    shape_mismatch = []
    matched = []
    for key, value in state_dict.items():
        if key not in target:
            unexpected.append(key)
        elif tuple(target[key].shape) != tuple(value.shape):
            shape_mismatch.append(
                {
                    "key": key,
                    "checkpoint_shape": list(value.shape),
                    "model_shape": list(target[key].shape),
                }
            )
        else:
            matched.append(key)
    for key in target:
        if key not in state_dict:
            missing.append(key)
    return {
        "matched": matched,
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": shape_mismatch,
    }


def format_load_report(report):
    lines = [
        "matched={}".format(len(report["matched"])),
        "missing={}".format(len(report["missing"])),
        "unexpected={}".format(len(report["unexpected"])),
        "shape_mismatch={}".format(len(report["shape_mismatch"])),
    ]
    for key in report["missing"]:
        lines.append("  missing: {}".format(key))
    for key in report["unexpected"]:
        lines.append("  unexpected: {}".format(key))
    for item in report["shape_mismatch"]:
        lines.append(
            "  shape_mismatch: {} checkpoint={} model={}".format(
                item["key"], item["checkpoint_shape"], item["model_shape"]
            )
        )
    return "\n".join(lines)


def _extract_state(checkpoint):
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"], checkpoint
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint["model"], checkpoint
    return checkpoint, {"model_state_dict": checkpoint}


def load_weights(model, path, map_location="cpu", strict=True):
    checkpoint = torch.load(path, map_location=map_location)
    state, meta = _extract_state(checkpoint)
    state = remap_state_dict(state)
    report = inspect_state_dict(model, state)
    print("[load_weights]\n{}".format(format_load_report(report)))
    if report["shape_mismatch"]:
        raise RuntimeError("Checkpoint has shape-mismatched tensors; refusing to skip layers")
    info = model.load_state_dict(state, strict=strict)
    return meta, info, report


def load_pretrained_backbone(model, path, map_location="cpu"):
    checkpoint = torch.load(path, map_location=map_location)
    state, _ = _extract_state(checkpoint)
    target = model.encoder.backbone.model.state_dict()
    remapped = {}
    skipped = []
    for key, value in state.items():
        key = key.replace("module.", "")
        if key.startswith("backbone.model."):
            key = key[len("backbone.model.") :]
        if key.startswith("model."):
            key = key[len("model.") :]
        if key.startswith("encoder.backbone.model."):
            key = key[len("encoder.backbone.model.") :]
        remapped[key] = value
    report = {
        "matched": [],
        "missing": [],
        "unexpected": [],
        "shape_mismatch": [],
        "skipped_head": [],
    }
    usable = {}
    for key, value in remapped.items():
        if key.startswith("head."):
            report["skipped_head"].append(key)
            skipped.append(key)
            continue
        if key not in target:
            report["unexpected"].append(key)
            skipped.append(key)
            continue
        if tuple(target[key].shape) != tuple(value.shape):
            report["shape_mismatch"].append(
                {
                    "key": key,
                    "checkpoint_shape": list(value.shape),
                    "model_shape": list(target[key].shape),
                }
            )
            skipped.append(key)
            continue
        usable[key] = value
        report["matched"].append(key)
    for key in target:
        if key not in remapped:
            report["missing"].append(key)
    print("[load_pretrained_backbone]\n{}".format(format_load_report(report)))
    if report["skipped_head"]:
        print("  skipped_head: {}".format(report["skipped_head"]))
    info = model.encoder.backbone.model.load_state_dict(usable, strict=False)
    report["loaded"] = len(usable)
    report["skipped"] = skipped
    report["load_missing"] = list(info.missing_keys)
    report["load_unexpected"] = list(info.unexpected_keys)
    return report
