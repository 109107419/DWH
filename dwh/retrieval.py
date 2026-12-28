"""Hash retrieval and mAP.

Two ranking protocols are provided:
  paper: original Top_N=-1 compatibility mode, which drops the last
         gallery item after Hamming ranking (`ranked[:-1]`).
  full:  uses the entire ranked gallery.
"""
import torch
import torch.nn as nn
import kornia.augmentation as Kg


def evaluate_map(gallery_codes, query_codes, gallery_labels, query_labels, protocol="paper"):
    if protocol not in ("paper", "full"):
        raise ValueError("protocol must be 'paper' or 'full'")
    num_query = query_labels.shape[0]
    mean_ap = 0.0
    gallery_size = gallery_codes.shape[0]
    for i in range(num_query):
        relevant = (query_labels[i, :] @ gallery_labels.t() > 0).float()
        hamming = gallery_codes.shape[1] - query_codes[i, :] @ gallery_codes.t()
        order = torch.argsort(hamming)
        ranked = relevant[order]
        if protocol == "paper":
            ranked = ranked[:-1]
        hit_count = int(ranked.sum().item())
        if hit_count == 0:
            continue
        score = torch.linspace(1, hit_count, hit_count, device=ranked.device)
        index = (torch.nonzero(ranked == 1, as_tuple=False).squeeze() + 1.0).float()
        if index.ndim == 0:
            index = index.unsqueeze(0)
        mean_ap += (score / index).mean()
    return float(mean_ap / num_query), gallery_size


@torch.no_grad()
def extract_codes(model, loader, device, n_classes):
    model.eval()
    crop_norm = nn.Sequential(
        Kg.CenterCrop(224),
        Kg.Normalize(
            mean=torch.as_tensor([0.485, 0.456, 0.406], device=device),
            std=torch.as_tensor([0.229, 0.224, 0.225], device=device),
        ),
    )
    codes = []
    labels = []
    for images, batch_labels in loader:
        images = images.to(device, non_blocking=True)
        batch_labels = batch_labels.to(device, non_blocking=True)
        images = crop_norm(images)
        outputs = model(images)
        codes.append(outputs)
        labels.append(batch_labels)
    codes = torch.sign(torch.cat(codes, 0))
    labels = torch.cat(labels, 0)
    if labels.dim() == 1:
        labels = torch.eye(n_classes, device=device)[labels.long()]
    return codes, labels


def run_retrieval(model, gallery_loader, query_loader, device, n_classes, protocol="paper"):
    gallery_codes, gallery_labels = extract_codes(model, gallery_loader, device, n_classes)
    query_codes, query_labels = extract_codes(model, query_loader, device, n_classes)
    mean_ap, gallery_size = evaluate_map(
        gallery_codes, query_codes, gallery_labels, query_labels, protocol=protocol
    )
    ranked_size = gallery_size - 1 if protocol == "paper" else gallery_size
    return {
        "mAP": mean_ap,
        "protocol": protocol,
        "gallery_size": gallery_size,
        "ranked_size": ranked_size,
        "query_size": int(query_labels.shape[0]),
    }
