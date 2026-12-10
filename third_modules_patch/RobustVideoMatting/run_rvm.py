"""Binary masks for a video split with RobustVideoMatting, in the layout run_sam.py --vis_format video writes.

Run from this directory (the caller chdirs here, like segment-anything). Reads $ROOT/images/{idx}.png in
frame order, writes $ROOT/masks/{idx}.png (0/255, image resolution) and $ROOT/masks.mp4 (original | masked).
Uses the model package directly rather than inference.py: that copy sorts frames as strings and needs pims/av.
"""
import os
import os.path as osp
from glob import glob
import argparse
import numpy as np
import cv2
import torch
from tqdm import tqdm

from model import MattingNetwork

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--downsample_ratio', type=float, dest='downsample_ratio') # default: longest side -> 512, as in inference.py
    parser.add_argument('--threshold', type=float, default=0.5, dest='threshold') # alpha above this is foreground
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args

# ---- setup ----
args = parse_args()
root_path = args.root_path
out_path = osp.join(root_path, 'masks')
os.makedirs(out_path, exist_ok=True)

model = MattingNetwork('resnet50').eval().cuda()
model.load_state_dict(torch.load('./model/rvm_resnet50.pth', map_location='cuda'))

# ---- main ----
frame_idx_list = sorted([int(osp.basename(x)[:-4]) for x in glob(osp.join(root_path, 'images', '*.png'))])
img_height, img_width = cv2.imread(osp.join(root_path, 'images', str(frame_idx_list[0]) + '.png')).shape[:2]
downsample_ratio = args.downsample_ratio if args.downsample_ratio is not None else min(512 / max(img_height, img_width), 1)
video_save = cv2.VideoWriter(osp.join(root_path, 'masks.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (img_width*2, img_height))

rec = [None] * 4 # recurrent states, carried across frames in temporal order
with torch.no_grad():
    for frame_idx in tqdm(frame_idx_list):

        # load image
        img = cv2.imread(osp.join(root_path, 'images', str(frame_idx) + '.png'))
        src = torch.from_numpy(img[:,:,::-1].copy()).cuda().permute(2,0,1)[None].float() / 255

        # matting
        _, pha, *rec = model(src, *rec, downsample_ratio)
        mask = (pha[0,0] > args.threshold).cpu().numpy()

        # save mask and visualization
        cv2.imwrite(osp.join(out_path, str(frame_idx) + '.png'), mask.astype(np.uint8) * 255)
        img_masked = img.copy()
        img_masked[~mask] = 0
        frame = np.concatenate((img, img_masked), 1)
        frame = cv2.putText(frame, str(frame_idx), (int(img_width*0.1), int(img_height*0.1)), cv2.FONT_HERSHEY_PLAIN, 2.0, (0,0,255), 3)
        video_save.write(frame.astype(np.uint8))
video_save.release()
