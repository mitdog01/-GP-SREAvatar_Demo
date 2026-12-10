# Union-Foreground (UFG) metrics: UFG-PSNR, UFG-SSIM, UFG-LPIPS, UFG-GMSM. the evaluation region is M_UFG = M_GT U M_Pred

import torch
import numpy as np
from torchmetrics.functional.image.lpips import _normalize_tensor
import torch.nn.functional as F

def to_tensor(img):
    # uint8 BGR (H,W,3) -> (1,3,H,W) RGB in 0..1, on the GPU
    return torch.from_numpy(np.ascontiguousarray(img)).cuda().flip(-1).permute(2, 0, 1).float()[None] / 255.  # BGR -> RGB on the GPU

# ============================================================
# UFG-GMSM
# ============================================================

def ufg_gmsm(pred, ref, mask, c=0.0026):
    """
    UFG-masked GMSM.

    pred, ref:
        (1,3,H,W), RGB [0,1]

    mask:
        (1,1,H,W), bool M_UFG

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

    # 2x2 average filtering + downsampling x2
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

    # gradient magnitude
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

    # Resize UFG mask
    mask_ds = F.interpolate(
        mask.float(),
        size=gms.shape[2:],
        mode='nearest'
    ).bool()

    values = gms[mask_ds]

    return values.mean()

class UFG:
    def __init__(self, psnr, lpips, ssim_kernel):
        # psnr: PeakSignalNoiseRatio(data_range=1), lpips: LearnedPerceptualImagePatchSimilarity(net_type="alex"), ssim_kernel: (3,1,11,11) Gaussian window. shared with FA, FG
        self.psnr_metric, self.lpips_metric, self.ssim_kernel = psnr, lpips, ssim_kernel

    def prepare(self, pred_img, gt_img, mask_gt, mask_out):
        # mask_gt, mask_out: the gt and pred masks read in grayscale
        # binary GT foreground mask
        mask_gt_tensor = torch.from_numpy(mask_gt > 127).cuda()[None, None]
        gt = to_tensor(gt_img)
        # 0.5 gray outside the GT foreground mask
        m3 = mask_gt_tensor.expand_as(gt).float()
        gt = gt * m3 + 0.5 * (1 - m3)

        # binary predicted foreground mask
        mask_pred = torch.from_numpy(mask_out > 127).cuda()[None, None]
        # union-foreground mask: M_UFG = M_GT U M_Pred
        mask = mask_gt_tensor | mask_pred
        out = to_tensor(pred_img)
        # 0.5 gray outside the predicted foreground mask
        m3 = mask_pred.expand_as(out).float()
        out = out * m3 + 0.5 * (1 - m3)
        return out, gt, mask

    def psnr(self, out, gt, mask):
        m3 = mask.expand_as(out)
        return float(self.psnr_metric(out[m3], gt[m3]))               # Eq. 4-5: the squared error sum over M_UFG divided by 3 * sum(M_UFG)

    def ssim(self, out, gt, mask):
        # Eq. 9-13. out, gt: (1,3,H,W) in 0..1. mask: (1,1,H,W) bool
        # the window statistics are weighted by M_UFG (Eq. 9-11), and only the positions whose center is in M_UFG are averaged (Eq. 13).
        # every position of the image is a window center. M_UFG is 0 outside the image, so the part of a window outside the image has no weight (zero padding of the masked terms)
        out, gt, m = out.double(), gt.double(), mask.double()
        filt = lambda x: F.conv2d(x, self.ssim_kernel, padding=5, groups=3)  # sum_q w_q x(q) over the window, per channel
        den = filt(m.expand(-1, 3, -1, -1)).clamp(min=1e-12)          # sum_q w_q M(q)
        mu_o, mu_g = filt(out * m) / den, filt(gt * m) / den            # Eq. 9
        var_o = (filt(out * out * m) / den - mu_o ** 2).clamp(min=0)    # Eq. 10: E[x^2] - mu^2 under the masked weights
        var_g = (filt(gt * gt * m) / den - mu_g ** 2).clamp(min=0)
        cov = filt(out * gt * m) / den - mu_o * mu_g                    # Eq. 11
        c1, c2 = 0.01 ** 2, 0.03 ** 2                                   # Eq. 7: (K1 * R)^2, (K2 * R)^2 with K1 = 0.01, K2 = 0.03, R = 1
        ssim_map = ((2 * mu_o * mu_g + c1) * (2 * cov + c2)) / ((mu_o ** 2 + mu_g ** 2 + c1) * (var_o + var_g + c2))  # Eq. 12, per channel
        return float(ssim_map.mean(1, keepdim=True)[mask].mean())       # Eq. 13: the channel mean of the map, averaged over the centers in M_UFG

    def lpips(self, out, gt, mask):
        # Eq. 14-19. out, gt: (1,3,H,W) in 0..1. mask: (1,1,H,W) bool
        net = self.lpips_metric.net
        outs0 = net.net.forward(net.scaling_layer(out * 2 - 1))         # the layer features f_l (Eq. 14). the input is normalized to [-1,1]
        outs1 = net.net.forward(net.scaling_layer(gt * 2 - 1))
        val = 0
        for kk in range(net.L):
            d = net.lins[kk]((_normalize_tensor(outs0[kk]) - _normalize_tensor(outs1[kk])) ** 2)  # D_l (Eq. 15), (1,1,Hl,Wl)
            m = F.interpolate(mask.float(), size=d.shape[2:], mode='nearest')                   # M_UFG^(l) (Eq. 17-18)
            if m.sum() > 0:                                                                     # a layer whose resized mask is empty contributes 0
                val = val + (d * m).sum() / m.sum()                                            # Eq. 19
        return float(val)

    def gmsm(self, out, gt, mask):
        return float(ufg_gmsm(out, gt, mask))

    def __call__(self, pred_img, gt_img, mask_gt, mask_out, metrics=('psnr', 'ssim', 'lpips', 'gmsm')):
        # None if the frame has no pixel in M_UFG. only the metrics given are computed
        out, gt, mask = self.prepare(pred_img, gt_img, mask_gt, mask_out)
        if not mask.any():
            return None
        return {'ufg_' + k: getattr(self, k)(out, gt, mask) for k in metrics}
