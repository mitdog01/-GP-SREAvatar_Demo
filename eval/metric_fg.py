# Foreground-normalized (FG) metrics: FG-PSNR, FG-SSIM, FG-LPIPS, FG-GMSM. the evaluation region is the gt foreground M_GT only

import torch
import numpy as np
from torchmetrics.functional.image.lpips import _normalize_tensor
import torch.nn.functional as F

def to_tensor(img):
    # uint8 BGR (H,W,3) -> (1,3,H,W) RGB in 0..1, on the GPU
    return torch.from_numpy(np.ascontiguousarray(img)).cuda().flip(-1).permute(2, 0, 1).float()[None] / 255.  # BGR -> RGB on the GPU

# ============================================================
# FG-GMSM
# ============================================================

def fg_gmsm(pred, ref, mask, c=0.0026):
    """
    Foreground-masked GMSM.

    pred, ref:
        (1,3,H,W), RGB in [0,1]

    mask:
        (1,1,H,W), bool M_GT

    Higher is better.
    """

    # RGB -> luminance
    pred_y = (
        0.299 * pred[:, 0:1] +
        0.587 * pred[:, 1:2] +
        0.114 * pred[:, 2:3]
    )

    ref_y = (
        0.299 * ref[:, 0:1] +
        0.587 * ref[:, 1:2] +
        0.114 * ref[:, 2:3]
    )

    # 2x2 average filtering + downsample x2
    pred_y = F.avg_pool2d(
        pred_y,
        kernel_size=2,
        stride=2
    )

    ref_y = F.avg_pool2d(
        ref_y,
        kernel_size=2,
        stride=2
    )

    # Prewitt filters
    hx = torch.tensor(
        [
            [1/3, 0, -1/3],
            [1/3, 0, -1/3],
            [1/3, 0, -1/3]
        ],
        dtype=pred.dtype,
        device=pred.device
    ).view(1, 1, 3, 3)

    hy = torch.tensor(
        [
            [1/3,  1/3,  1/3],
            [0,    0,    0],
            [-1/3, -1/3, -1/3]
        ],
        dtype=pred.dtype,
        device=pred.device
    ).view(1, 1, 3, 3)

    pred_gx = F.conv2d(
        pred_y,
        hx,
        padding=1
    )

    pred_gy = F.conv2d(
        pred_y,
        hy,
        padding=1
    )

    ref_gx = F.conv2d(
        ref_y,
        hx,
        padding=1
    )

    ref_gy = F.conv2d(
        ref_y,
        hy,
        padding=1
    )

    # Gradient magnitude
    m_pred = torch.sqrt(
        pred_gx ** 2 +
        pred_gy ** 2
    )

    m_ref = torch.sqrt(
        ref_gx ** 2 +
        ref_gy ** 2
    )

    # Gradient Magnitude Similarity
    gms = (
        2 * m_pred * m_ref + c
    ) / (
        m_pred ** 2 +
        m_ref ** 2 +
        c
    )

    # resize M_GT to GMS resolution
    mask_ds = F.interpolate(
        mask.float(),
        size=gms.shape[2:],
        mode='nearest'
    ).bool()

    values = gms[mask_ds]

    return values.mean()

class FG:
    def __init__(self, psnr, lpips, ssim_kernel):
        # psnr: PeakSignalNoiseRatio(data_range=1), lpips: LearnedPerceptualImagePatchSimilarity(net_type="alex"), ssim_kernel: (3,1,11,11) Gaussian window. shared with FA, UFG
        self.psnr_metric, self.lpips_metric, self.ssim_kernel = psnr, lpips, ssim_kernel

    def prepare(self, pred_img, gt_img, mask_img):
        # mask_img: the gt mask read in grayscale
        mask = torch.from_numpy(mask_img > 127).cuda()[None, None]
        gt = to_tensor(gt_img)
        # 0.5 gray outside the GT foreground mask
        m3 = mask.expand_as(gt).float()
        gt = gt * m3 + 0.5 * (1 - m3)

        out = to_tensor(pred_img)
        # 0.5 gray outside the GT foreground mask
        m3 = mask.expand_as(out).float()
        out = out * m3 + 0.5 * (1 - m3)
        return out, gt, mask

    def psnr(self, out, gt, mask):
        m3 = mask.expand_as(out)
        return float(self.psnr_metric(out[m3], gt[m3]))                # Eq. 2: the squared error sum over M_GT divided by 3 * sum(M_GT)

    def ssim(self, out, gt, mask):
        # FG-SSIM using M_GT as the evaluation support. out, gt: (1,3,H,W) in 0..1. mask: (1,1,H,W) bool
        # the window statistics are weighted by M_GT (Eq. 6-8), and only the positions whose center is in M_GT are averaged (Eq. 10).
        # every position of the image is a window center. M_GT is 0 outside the image, so the part of a window outside the image has no weight (zero padding of the masked terms)
        out, gt, m = out.double(), gt.double(), mask.double()
        filt = lambda x: F.conv2d(x, self.ssim_kernel, padding=5, groups=3)  # sum_q w_q x(q) over the window, per channel
        den = filt(m.expand(-1, 3, -1, -1)).clamp(min=1e-12)          # sum_q w_q M(q)
        mu_o, mu_g = filt(out * m) / den, filt(gt * m) / den            # Eq. 6
        var_o = (filt(out * out * m) / den - mu_o ** 2).clamp(min=0)    # Eq. 7: E[x^2] - mu^2 under the masked weights
        var_g = (filt(gt * gt * m) / den - mu_g ** 2).clamp(min=0)
        cov = filt(out * gt * m) / den - mu_o * mu_g                    # Eq. 8
        c1, c2 = 0.01 ** 2, 0.03 ** 2                                   # (K1 * R)^2, (K2 * R)^2 with K1 = 0.01, K2 = 0.03, R = 1
        ssim_map = ((2 * mu_o * mu_g + c1) * (2 * cov + c2)) / ((mu_o ** 2 + mu_g ** 2 + c1) * (var_o + var_g + c2))  # Eq. 9, per channel
        return float(ssim_map.mean(1, keepdim=True)[mask].mean())       # Eq. 10: the channel mean of the map, averaged over the centers in M_GT

    def lpips(self, out, gt, mask):
        # FG-LPIPS using M_GT as the evaluation support. out, gt: (1,3,H,W) in 0..1. mask: (1,1,H,W) bool
        # the same network and learned layer weights as torchmetrics LPIPS (AlexNet). the spatial average of each layer is replaced by the M_GT-weighted average.
        net = self.lpips_metric.net
        outs0 = net.net.forward(net.scaling_layer(out * 2 - 1))         # the layer features f_l. the input is normalized to [-1,1]
        outs1 = net.net.forward(net.scaling_layer(gt * 2 - 1))
        val = 0
        for kk in range(net.L):
            d = net.lins[kk]((_normalize_tensor(outs0[kk]) - _normalize_tensor(outs1[kk])) ** 2)  # D_l (Eq. 11), (1,1,Hl,Wl)
            m = F.interpolate(mask.float(), size=d.shape[2:], mode='nearest')                   # M_GT^(l) (Eq. 12)
            if m.sum() > 0:                                                                     # a layer whose resized mask is empty contributes 0
                val = val + (d * m).sum() / m.sum()                                            # Eq. 13
        return float(val)

    def gmsm(self, out, gt, mask):
        return float(fg_gmsm(out, gt, mask))

    def __call__(self, pred_img, gt_img, mask_img, metrics=('psnr', 'ssim', 'lpips', 'gmsm')):
        # None if the frame has no pixel in M_GT. only the metrics given are computed
        out, gt, mask = self.prepare(pred_img, gt_img, mask_img)
        if not mask.any():
            return None
        return {'fg_' + k: getattr(self, k)(out, gt, mask) for k in metrics}
