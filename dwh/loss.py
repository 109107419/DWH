"""improved_csq loss used by the paper DWH run."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HashProxy(nn.Module):
    def __init__(self, temp):
        super(HashProxy, self).__init__()
        self.temp = temp

    def forward(self, x, proxies, labels):
        x = F.normalize(x, p=2, dim=-1)
        proxies = F.normalize(proxies, p=2, dim=-1)
        logits = F.linear(x, proxies) / self.temp
        labels = labels.float()
        if labels.dim() == 1:
            num_classes = logits.shape[1]
            one_hot = torch.zeros(labels.shape[0], num_classes, device=labels.device)
            one_hot.scatter_(1, labels.long().unsqueeze(1), 1)
            labels = one_hot
        elif labels.shape[1] != logits.shape[1]:
            if labels.shape[1] > logits.shape[1]:
                labels = labels[:, : logits.shape[1]]
            else:
                pad = torch.zeros(labels.shape[0], logits.shape[1] - labels.shape[1], device=labels.device)
                labels = torch.cat([labels, pad], dim=1)
        if labels.dim() > 1:
            row_sums = torch.sum(labels, dim=1, keepdim=True)
            row_sums = torch.where(row_sums == 0, torch.ones_like(row_sums), row_sums)
            labels = labels / row_sums.expand_as(labels)
        return torch.mean(torch.sum(-labels * F.log_softmax(logits, -1), -1))


class HashDistill(nn.Module):
    def forward(self, student, teacher):
        return (1 - F.cosine_similarity(student, teacher.detach())).mean()


class BCEQuantization(nn.Module):
    def __init__(self, std):
        super(BCEQuantization, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.std = std

    def _normal_prob(self, x, mean, std):
        return torch.exp(-0.5 * ((x - mean) / std) ** 2)

    def forward(self, x):
        prob_pos = self._normal_prob(x, mean=1.0, std=self.std)
        prob_neg = self._normal_prob(x, mean=-1.0, std=self.std)
        target = (x.sign().detach() + 1.0) / 2.0
        loss_pos = self.bce(prob_pos, target)
        loss_neg = self.bce(prob_neg, 1 - target)
        return loss_pos + loss_neg


class ImprovedCSQHashLoss(nn.Module):
    def __init__(
        self,
        hash_bits,
        num_classes,
        temperature=0.5,
        lambda_center=0.1,
        lambda_orthogonal=0.01,
        lambda_brc=0.6,
        lambda_dist=0.1,
        lambda2=0.1,
        lambda_reg=0.6,
    ):
        super(ImprovedCSQHashLoss, self).__init__()
        self.num_classes = num_classes
        self.temperature = temperature
        self.lambda_center = lambda_center
        self.lambda_orthogonal = lambda_orthogonal
        self.lambda_brc = lambda_brc
        self.lambda_dist = lambda_dist
        self.lambda2 = lambda2
        self.lambda_reg = lambda_reg
        self.hp_criterion = HashProxy(temperature)
        self.hd_criterion = HashDistill()
        self.reg_criterion = BCEQuantization(0.5)
        self.class_centers = nn.Parameter(torch.randn(num_classes, hash_bits))
        nn.init.xavier_uniform_(self.class_centers, gain=1.0)

    def _compute_quantization_loss(self, hash_codes):
        hash_codes_tanh = torch.tanh(hash_codes)
        csq_loss = torch.mean((hash_codes_tanh.abs() - 1) ** 2)
        dhd_bce_loss = self.reg_criterion(hash_codes)
        return self.lambda_reg * csq_loss + (1 - self.lambda_reg) * dhd_bce_loss

    def _compute_center_loss(self, hash_codes, labels):
        hash_codes_norm = F.normalize(hash_codes, p=2, dim=1)
        centers_norm = F.normalize(torch.tanh(self.class_centers), p=2, dim=1)
        all_similarities = torch.mm(hash_codes_norm, centers_norm.t()) / self.temperature
        if labels.dim() == 1:
            return F.cross_entropy(all_similarities, labels.long())
        return F.binary_cross_entropy_with_logits(all_similarities, labels.float())

    def _compute_orthogonal_loss(self):
        centers_norm = F.normalize(torch.tanh(self.class_centers), p=2, dim=1)
        center_sim = torch.mm(centers_norm, centers_norm.t())
        eye = torch.eye(self.num_classes, device=center_sim.device)
        return torch.mean((center_sim - eye) ** 2)

    def forward(self, student, teacher, proxies, labels):
        proxy_loss = self.hp_criterion(teacher, proxies, labels)
        distill_loss = self.hd_criterion(student, teacher)
        bce_loss = self.reg_criterion(teacher)
        quantization_loss = self._compute_quantization_loss(teacher)
        center_loss = self._compute_center_loss(teacher, labels)
        orthogonal_loss = self._compute_orthogonal_loss()
        total_loss = (
            1.0 * proxy_loss
            + self.lambda_dist * distill_loss
            + self.lambda2 * bce_loss
            + self.lambda_center * center_loss
            + self.lambda_orthogonal * orthogonal_loss
            + self.lambda_brc * quantization_loss
        )
        components = {
            "proxy": proxy_loss.item(),
            "distill": distill_loss.item(),
            "bce": bce_loss.item(),
            "center": center_loss.item(),
            "orthogonal": orthogonal_loss.item(),
            "quantization": quantization_loss.item(),
            "total": total_loss.item(),
        }
        return total_loss, components
