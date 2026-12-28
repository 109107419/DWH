"""WTConvNeXt-Tiny backbone used by DWH.

The block layout follows ConvNeXt / timm and replaces the depthwise
convolution with WTConv2d. Wavelet levels of the paper model are
(5, 4, 3, 2). Backbone SE / CBAM / self-attention are disabled.
"""
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wtconv import WTConv2d


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    if hasattr(nn.init, "trunc_normal_"):
        return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)
    with torch.no_grad():
        tensor.normal_(mean, std)
        tensor.clamp_(min=a, max=b)
        return tensor


class LayerNorm2d(nn.LayerNorm):
    def __init__(self, num_channels, eps=1e-6):
        super(LayerNorm2d, self).__init__(num_channels, eps=eps)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super(Mlp, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x.div(keep) * mask


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // reduction, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out


class WTConvNeXtBlock(nn.Module):
    def __init__(self, dim, kernel_size=5, drop_path=0.0, ls_init_value=1e-6, wt_levels=1):
        super(WTConvNeXtBlock, self).__init__()
        self.conv_dw = WTConv2d(dim, dim, kernel_size=kernel_size, stride=1, bias=True, wt_levels=wt_levels)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(4 * dim), act_layer=nn.GELU)
        self.gamma = nn.Parameter(ls_init_value * torch.ones(dim)) if ls_init_value is not None else None
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.attn = nn.Identity()
        self.self_attn = nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.conv_dw(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.mlp(x)
        x = x.permute(0, 3, 1, 2)
        x = self.self_attn(x)
        if self.gamma is not None:
            x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        x = self.drop_path(x) + shortcut
        return x


class WTConvNeXtStage(nn.Module):
    def __init__(self, in_chs, out_chs, depth, stride, wt_levels, drop_path_rates, kernel_size=5):
        super(WTConvNeXtStage, self).__init__()
        if in_chs != out_chs or stride > 1:
            self.downsample = nn.Sequential(
                LayerNorm2d(in_chs),
                nn.Conv2d(in_chs, out_chs, kernel_size=2 if stride > 1 else 1, stride=stride, bias=True),
            )
        else:
            self.downsample = nn.Identity()
        blocks = []
        for i in range(depth):
            blocks.append(
                WTConvNeXtBlock(
                    dim=out_chs,
                    kernel_size=kernel_size,
                    drop_path=drop_path_rates[i],
                    wt_levels=wt_levels,
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.downsample(x)
        return self.blocks(x)


class NormHead(nn.Module):
    """Unused classifier head kept so released checkpoints match the trained layout."""

    def __init__(self, in_features, num_classes=0):
        super(NormHead, self).__init__()
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.norm = LayerNorm2d(in_features)
        self.flatten = nn.Flatten(1)
        self.pre_logits = nn.Identity()
        self.drop = nn.Dropout(0.0)
        self.fc = nn.Identity() if num_classes <= 0 else nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = self.global_pool(x)
        x = self.norm(x)
        x = self.flatten(x)
        x = self.pre_logits(x)
        x = self.drop(x)
        return self.fc(x)


class WTConvNeXt(nn.Module):
    def __init__(
        self,
        depths=(3, 3, 9, 3),
        dims=(96, 192, 384, 768),
        wt_levels=(5, 4, 3, 2),
        drop_path_rate=0.0,
        num_classes=0,
    ):
        super(WTConvNeXt, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4, bias=True),
            LayerNorm2d(dims[0]),
        )
        dp_rates = [x.tolist() for x in torch.linspace(0, drop_path_rate, sum(depths)).split(depths)]
        stages = []
        prev_chs = dims[0]
        for i in range(4):
            stages.append(
                WTConvNeXtStage(
                    in_chs=prev_chs,
                    out_chs=dims[i],
                    depth=depths[i],
                    stride=1 if i == 0 else 2,
                    wt_levels=wt_levels[i],
                    drop_path_rates=dp_rates[i],
                )
            )
            prev_chs = dims[i]
        self.stages = nn.Sequential(*stages)
        self.norm_pre = nn.Identity()
        self.head = NormHead(prev_chs, num_classes=num_classes)
        self.apply(partial(self._init_weights))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Conv2d):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_features(self, x):
        features = {}
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            x = stage(x)
            features["stage{}".format(i + 1)] = x
        return features

    def forward(self, x):
        feats = self.forward_features(x)
        return self.head(feats["stage4"])


def wtconvnext_tiny(wt_levels=(5, 4, 3, 2), drop_path_rate=0.0, num_classes=0):
    return WTConvNeXt(
        depths=(3, 3, 9, 3),
        dims=(96, 192, 384, 768),
        wt_levels=wt_levels,
        drop_path_rate=drop_path_rate,
        num_classes=num_classes,
    )
