import os
import os.path as osp
from glob import glob
import json
import argparse
import numpy as np
import cv2
from tqdm import tqdm

HAIR = 3 # sapiens segmentation class index (run_sapiens_seg.py NAME)
L_SHOULDER, R_SHOULDER = 5, 6 # index of the 133 whole-body keypoints

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args

def crop_face(root_path):
    """Crop the head: top of the hair down to the shoulder line, as wide as the shoulders.

    LivePortrait runs with flag_do_crop False on these, so the crop has to be the face-cropping
    space itself. Uses sapiens segmentation for the top of the head because the keypoints stop at
    the eyes and ears, which cuts the hair off.
    """
    save_path = osp.join(root_path, 'face_crops')
    os.makedirs(osp.join(save_path, 'images'), exist_ok=True)
    os.makedirs(osp.join(save_path, 'bbox'), exist_ok=True)

    frame_idx_list = sorted([int(osp.basename(x)[:-4]) for x in glob(osp.join(root_path, 'images', '*.png'))])
    for frame_idx in tqdm(frame_idx_list, desc='crop face'):
        img = cv2.imread(osp.join(root_path, 'images', str(frame_idx) + '.png'))
        img_height, img_width = img.shape[:2]

        # top of the hair
        seg = np.load(osp.join(root_path, 'segs', str(frame_idx) + '_seg.npy'))
        ys, _ = np.where(seg == HAIR)
        assert len(ys) > 0, 'no hair segmented in frame ' + str(frame_idx)
        ymin = int(ys.min())

        # shoulder line
        with open(osp.join(root_path, 'keypoints_whole_body', str(frame_idx) + '.json')) as f:
            kpt = np.array(json.load(f), dtype=np.float32)
        shoulder = kpt[[L_SHOULDER, R_SHOULDER], :2]
        xmin, xmax = int(shoulder[:, 0].min()), int(shoulder[:, 0].max())
        ymax = int(shoulder[:, 1].max())

        # square box around the center. LivePortrait force-resizes the source to 256x256 and the
        # driving video is square, so a non-square crop would come out stretched
        x_center, y_center = (xmin + xmax) / 2., (ymin + ymax) / 2.
        size = int(max(xmax - xmin, ymax - ymin))
        xmin, ymin = int(x_center - size / 2.), int(y_center - size / 2.)
        bbox = [xmin, ymin, size, size] # xywh, may stick out of the image
        assert size > 0, 'degenerate face bbox in frame ' + str(frame_idx)

        # pad rather than clamp, so the crop stays square
        crop = np.zeros((size, size, 3), dtype=img.dtype)
        x0, y0 = max(xmin, 0), max(ymin, 0)
        x1, y1 = min(xmin + size, img_width), min(ymin + size, img_height)
        crop[y0-ymin:y1-ymin, x0-xmin:x1-xmin] = img[y0:y1, x0:x1]

        cv2.imwrite(osp.join(save_path, 'images', str(frame_idx) + '.png'), crop)
        with open(osp.join(save_path, 'bbox', str(frame_idx) + '.json'), 'w') as f:
            json.dump(bbox, f)

args = parse_args()
crop_face(args.root_path)