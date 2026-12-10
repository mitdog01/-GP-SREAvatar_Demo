# FA, FG and UFG metrics (PSNR, SSIM, LPIPS, GMSM) of one image pair. the four images have the same size; the masks are
# white on the person
#     python eval.py --gt gt.png --mask gt_mask.png --pred pred.png --pred_mask pred_mask.png [--save_path results.json]

import cv2
import torch
import os
import os.path as osp
import json
import time
from torchmetrics import PeakSignalNoiseRatio
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchmetrics.functional.image.utils import _gaussian_kernel_2d
import argparse
from metric_fa import FA
from metric_fg import FG
from metric_ufg import UFG

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', type=str, dest='gt', required=True) # gt image
    parser.add_argument('--mask', type=str, dest='mask', required=True) # gt mask image
    parser.add_argument('--pred', type=str, dest='pred', required=True) # pred image
    parser.add_argument('--pred_mask', type=str, dest='pred_mask', required=True) # pred mask image
    parser.add_argument('--save_path', type=str, dest='save_path') # json, not saved if not given. saved as <name>_<MMDD_HHMMSS>.json
    parser.add_argument('--metrics', type=str, nargs='+', dest='metrics', default=['psnr', 'ssim', 'lpips', 'gmsm'], choices=['psnr', 'ssim', 'lpips', 'gmsm']) # computed for FA, FG, UFG
    return parser.parse_args()

def load(path, flag=cv2.IMREAD_COLOR):
    img = cv2.imread(path, flag)
    assert img is not None, 'Cannot read ' + path
    return img


args = parse_args()

# read once
gt_img = load(args.gt)
pred_img = load(args.pred)
mask_gt_color = load(args.mask) # FA reads the gt mask in color
mask_gt = load(args.mask, cv2.IMREAD_GRAYSCALE) # FG, UFG read it in grayscale
mask_pred = load(args.pred_mask, cv2.IMREAD_GRAYSCALE)
assert pred_img.shape == gt_img.shape == mask_gt_color.shape, 'the images and mask differ in size'
assert gt_img.shape[:2] == mask_gt.shape == mask_pred.shape, 'the images and masks differ in size'


psnr = PeakSignalNoiseRatio(data_range=1).cuda()
lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex").cuda()
ssim_kernel = _gaussian_kernel_2d(3, [11, 11], [1.5, 1.5], torch.float64, 'cuda')  # (3,1,11,11) Gaussian window, sigma 1.5, sum 1, as torchmetrics SSIM
fa = FA(psnr, lpips)
fg = FG(psnr, lpips, ssim_kernel)
ufg = UFG(psnr, lpips, ssim_kernel)

name = osp.splitext(osp.basename(args.pred))[0] # file name
print('evaluating ' + name + ': ' + args.pred)
results = {'fa': fa(pred_img, gt_img, mask_gt_color, args.metrics),
           'fg': fg(pred_img, gt_img, mask_gt, args.metrics),
           'ufg': ufg(pred_img, gt_img, mask_gt, mask_pred, args.metrics)}
assert results['fg'] is not None, 'The image has no pixel in M_GT.'
assert results['ufg'] is not None, 'The image has no pixel in M_UFG.'

# print the table
print('data path: ' + args.gt)
name_width = max(len('method'), len(name))
cols = [(kind, k, (kind.upper() + '-' + k.split('_')[-1].upper()) if kind != 'fa' else k.upper()) for kind in results for k in results[kind]]
print('%s | %s' % ('method'.ljust(name_width), ' '.join('%10s' % c[2] for c in cols)))
print('%s | %s' % (name.ljust(name_width), ' '.join('%10.4f' % results[c[0]][c[1]] for c in cols)))

# save
if args.save_path:
    args.save_path = '%s_%s%s' % (osp.splitext(args.save_path)[0], time.strftime('%m%d_%H%M%S'), osp.splitext(args.save_path)[1]) # timestamp, not to overwrite
    save_dir = osp.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    with open(args.save_path, 'w') as f:
        json.dump(dict(results, data_path=args.gt, pred_path=args.pred, pred_mask_path=args.pred_mask), f, indent=2)
    print('saved to ' + args.save_path)
