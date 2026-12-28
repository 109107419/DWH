"""DWH encoder: WTConvNeXt-Tiny, FGSF with post-fusion CBAM, and hash head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .wtconvnext import CBAM, wtconvnext_tiny


class HashHead(nn.Module):
    def __init__(self, fc_dim, n_bits, n_classes):
        super(HashHead, self).__init__()
        self.Hash = nn.Sequential(
            nn.Linear(fc_dim, n_bits, bias=False),
            nn.LayerNorm(n_bits),
        )
        self.P = nn.Parameter(torch.FloatTensor(n_classes, n_bits), requires_grad=True)
        nn.init.xavier_uniform_(self.P, gain=nn.init.calculate_gain("tanh"))

    def forward(self, x):
        return torch.tanh(self.Hash(x))


class Stage34FAWaveletSpatialFusion(nn.Module):
    """Frequency-guided spatial fusion of stage-3 and stage-4 maps."""

    def __init__(self, in_channels_list, out_channels, wm_mid_channels=24):
        super(Stage34FAWaveletSpatialFusion, self).__init__()
        assert len(in_channels_list) == 2
        self.lateral_convs = nn.ModuleList(
            [
                nn.Conv2d(in_channels_list[0], out_channels, 1),
                nn.Conv2d(in_channels_list[1], out_channels, 1),
            ]
        )
        c = int(wm_mid_channels)
        self.wm_stem = nn.Sequential(
            nn.Conv2d(4, c // 2, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 2, c, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.fa_cond = nn.Linear(3, c, bias=True)
        self.wm_refine = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.head3 = nn.Conv2d(c, 1, kernel_size=1, bias=True)
        self.head4 = nn.Conv2d(c, 1, kernel_size=1, bias=True)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.post_cbam = CBAM(out_channels)

    @staticmethod
    def _haar_four_channel(x1):
        x = x1.float()
        h, w = x.shape[-2:]
        h2, w2 = h - (h % 2), w - (w % 2)
        x = x[..., :h2, :w2]
        ll = (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] + x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) * 0.25
        lh = (x[..., 0::2, 0::2] - x[..., 0::2, 1::2] + x[..., 1::2, 0::2] - x[..., 1::2, 1::2]) * 0.25
        hl = (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] - x[..., 1::2, 0::2] - x[..., 1::2, 1::2]) * 0.25
        hh = (x[..., 0::2, 0::2] - x[..., 0::2, 1::2] - x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) * 0.25
        return torch.cat([ll, lh, hl, hh], dim=1)

    def _fa_vec_log(self, mix):
        x = mix.float()
        h, w = x.shape[-2:]
        h2, w2 = h - (h % 2), w - (w % 2)
        x = x[..., :h2, :w2]
        ll = (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] + x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) * 0.25
        lh = (x[..., 0::2, 0::2] - x[..., 0::2, 1::2] + x[..., 1::2, 0::2] - x[..., 1::2, 1::2]) * 0.25
        hl = (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] - x[..., 1::2, 0::2] - x[..., 1::2, 1::2]) * 0.25
        hh = (x[..., 0::2, 0::2] - x[..., 0::2, 1::2] - x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) * 0.25
        e_lf = ll.pow(2).mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
        e_hf = (lh.pow(2) + hl.pow(2) + hh.pow(2)).mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
        r = e_hf / (e_hf + e_lf + 1e-6)
        log_ehf = torch.log(e_hf + 1e-6)
        log_elf = torch.log(e_lf + 1e-6)
        return torch.cat([r, log_ehf, log_elf], dim=1)

    def forward(self, features):
        stage3 = self.lateral_convs[0](features["stage3"])
        stage4 = self.lateral_convs[1](features["stage4"])
        if stage3.shape[-2:] != stage4.shape[-2:]:
            stage3 = F.interpolate(stage3, size=stage4.shape[-2:], mode="bilinear", align_corners=False)

        mix = 0.5 * (stage3 + stage4)
        fa_vec = self._fa_vec_log(mix)
        x_gray = mix.mean(dim=1, keepdim=True)
        bands = self._haar_four_channel(x_gray)
        z = self.wm_stem(bands)
        z = F.interpolate(z, size=stage4.shape[-2:], mode="bilinear", align_corners=False)
        cond = self.fa_cond(fa_vec)
        z = z + cond.view(-1, z.shape[1], 1, 1)
        z = self.wm_refine(z)
        a3 = torch.sigmoid(self.head3(z))
        a4 = torch.sigmoid(self.head4(z))
        fused = a3 * stage3 + a4 * stage4
        fused = fused.float().contiguous()
        if fused.is_cuda:
            with torch.cuda.amp.autocast(enabled=False):
                fused = self.fusion_conv(fused)
        else:
            fused = self.fusion_conv(fused)
        fused = self.post_cbam(fused)
        return {"stage4": fused}


class WTConvNeXtFPN(nn.Module):
    def __init__(self, wt_levels=(5, 4, 3, 2), out_channels=256, wm_mid_channels=24, drop_path_rate=0.0):
        super(WTConvNeXtFPN, self).__init__()
        self.backbone = nn.Module()
        self.backbone.model = wtconvnext_tiny(wt_levels=wt_levels, drop_path_rate=drop_path_rate, num_classes=0)
        self.fusion = Stage34FAWaveletSpatialFusion(
            in_channels_list=[384, 768],
            out_channels=out_channels,
            wm_mid_channels=wm_mid_channels,
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)

    def forward_features(self, x):
        return self.backbone.model.forward_features(x)

    def forward(self, x):
        features = self.forward_features(x)
        fused = self.fusion(features)["stage4"]
        pooled = self.global_pool(fused)
        return pooled.flatten(1)


class DWHNet(nn.Module):
    """Shared student/teacher network used by DWH."""

    def __init__(self, n_bits, n_classes, wt_levels=(5, 4, 3, 2), out_channels=256, wm_mid_channels=24):
        super(DWHNet, self).__init__()
        self.encoder = WTConvNeXtFPN(
            wt_levels=wt_levels,
            out_channels=out_channels,
            wm_mid_channels=wm_mid_channels,
        )
        self.hash_head = HashHead(out_channels, n_bits, n_classes)

    def forward(self, x):
        return self.hash_head(self.encoder(x))

    def backbone_parameters(self):
        return self.encoder.parameters()

    def hash_parameters(self):
        return self.hash_head.parameters()
