# Full-area (FA) metrics: PSNR, SSIM, LPIPS, GMSM of the whole image, 0.5 gray outside the gt mask

import torch
import numpy as np
import torch.nn.functional as F
from torchmetrics import StructuralSimilarityIndexMeasure

def to_tensor(img):
    # uint8 BGR (H,W,3) -> (1,3,H,W) RGB in 0..1, on the GPU
    return torch.from_numpy(np.ascontiguousarray(img)).cuda().flip(-1).permute(2, 0, 1).float()[None] / 255.  # BGR -> RGB on the GPU

# ============================================================
# GMSM
# ============================================================

def gmsm(pred, ref, c=0.0026):
    """
    Gradient Magnitude Similarity Mean (GMSM).

    pred, ref:
        (1,3,H,W), RGB, range [0,1]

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

    # 2x2 average filtering + downsampling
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

    # gradients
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

    # GMS map
    gms = (
        2 * m_pred * m_ref + c
    ) / (
        m_pred ** 2 +
        m_ref ** 2 +
        c
    )

    return gms.mean()

class FA:
    def __init__(self, psnr, lpips):
        # psnr: PeakSignalNoiseRatio(data_range=1), lpips: LearnedPerceptualImagePatchSimilarity(net_type="alex"), shared with FG, UFG
        self.psnr_metric, self.lpips_metric = psnr, lpips
        self.ssim_metric = StructuralSimilarityIndexMeasure(data_range=1).cuda()

    def prepare(self, pred_img, gt_img, mask_img):
        # mask_img: the gt mask read in color
        out, gt, mask = (to_tensor(img) for img in (pred_img, gt_img, mask_img))

        # binarize GT mask
        mask = (mask > 0.5).float()

        # exclude background pixels, 0.5 gray outside the gt mask
        bg = 0.5
        out = out * mask + bg * (1 - mask)
        gt = gt * mask + bg * (1 - mask)
        return out, gt

    def psnr(self, out, gt):
        return float(self.psnr_metric(out, gt))

    def ssim(self, out, gt):
        return float(self.ssim_metric(out, gt))

    def lpips(self, out, gt):
        return float(self.lpips_metric(out * 2 - 1, gt * 2 - 1))  # lpips in [-1,1]

    def gmsm(self, out, gt):
        return float(gmsm(out, gt))

    def __call__(self, pred_img, gt_img, mask_img, metrics=('psnr', 'ssim', 'lpips', 'gmsm')):
        # only the metrics given are computed
        out, gt = self.prepare(pred_img, gt_img, mask_img)
        return {k: getattr(self, k)(out, gt) for k in metrics}
