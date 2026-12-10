"""Crop body parts out of each image using the sapiens seg, saved as flat files in $ROOT_PATH/parts_crop.

Each part's bbox is the extent of its seg labels, extended by 1.25 and clipped to the image (same
get_bbox and ratio as run_body_patch_sr.py). An arm part with no seg pixels (long sleeves), or lbody / foot, falls back
to a box around its whole-body keypoints. Limb parts along a chain (upper_arm -> lower_arm -> hand)
are then stretched toward their neighbours by OVERLAP of the neighbour's size so consecutive crops
overlap a little. Legs carry no seg detail under clothing, so upper_leg / lower_leg are the lbody box
split vertically with an overlap band. Output: parts_crop/<frame>_<part>.png and <frame>_vis.png, plus the clipped
box of every crop as xywh in parts_crop/bbox/<frame>_<part>.json (the image's own frame; avatar scales it to captured_sr).

Usage (from preprocess/tools):
    python crop_seg_parts.py --root_path $ROOT_PATH/captured [--img_dir images]
"""
import argparse
import json
import os
import os.path as osp
import sys
from glob import glob

import cv2
import numpy as np

cur_path = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, osp.join(cur_path, '..', 'main'))
sys.path.insert(0, osp.join(cur_path, '..', 'common'))
from utils.preprocessing import get_bbox

LEG_PIECES = {'upper_leg': (0.0, 0.6), 'lower_leg': (0.5, 1.0)} # fractions of the lbody box height; the 0.5-0.6 band overlaps

PARTS = { # no head: the face patch (run_supir.py) covers it, and avatar's cfg.parts_patch_names leaves it out
    'ubody': ['Upper_Clothing'], # the shirt only, no arms
    'lbody': ['Lower_Clothing', 'Left_Upper_Leg', 'Right_Upper_Leg', 'Left_Lower_Leg', 'Right_Lower_Leg', 'Left_Foot', 'Right_Foot', 'Left_Shoe', 'Right_Shoe', 'Left_Sock', 'Right_Sock'],
    'l_arm': ['Left_Upper_Arm', 'Left_Lower_Arm', 'Left_Hand'],    'r_arm': ['Right_Upper_Arm', 'Right_Lower_Arm', 'Right_Hand'], # whole arm, shoulder to fingers
    'l_upper_arm': ['Left_Upper_Arm'],   'r_upper_arm': ['Right_Upper_Arm'],
    'l_lower_arm': ['Left_Lower_Arm'],   'r_lower_arm': ['Right_Lower_Arm'],
    'l_hand': ['Left_Hand'],             'r_hand': ['Right_Hand'],
    'foot': ['Left_Foot', 'Left_Shoe', 'Left_Sock', 'Right_Foot', 'Right_Shoe', 'Right_Sock'], # both feet in one crop
}
EXTEND_RATIO = 1.25 # seg box extension of every part not listed in PART_RATIO
PART_RATIO = {'l_hand': 2.0, 'r_hand': 2.0}
MIN_PART_PIXEL = 100 # a seg part with fewer pixels is treated as missing (stray labels)
# fallback for the arm parts the seg misses: a sleeve is labeled as clothing, so a long-sleeve subject has no arm pixels.
# then the box comes from the whole-body keypoints. COCO body joints: 5/6 shoulder, 7/8 elbow, 9/10 wrist (left/right)
ARM_KPTS = {
    'l_arm': [5, 7, 9],        'r_arm': [6, 8, 10],  # shoulder to wrist (the hand box is unioned in below)
    'l_upper_arm': [5, 7],     'r_upper_arm': [6, 8],
    'l_lower_arm': [7, 9],     'r_lower_arm': [8, 10],
}
LEG_KPTS = { # same fallback for the legs (feet out of frame or unlabeled, seg miss). 11/12 hip, 13/14 knee, 15/16 ankle,
    'lbody': [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], # 17-19 / 20-22 left / right big toe, small toe, heel
    'foot': [15, 16, 17, 18, 19, 20, 21, 22], # upper_leg / lower_leg are split off lbody below, so they follow
}
KPT_CONF = 0.3
ARM_THICKNESS = 0.4 # two joints make a line: the box's short side is raised to this fraction of its long side
UNION_NEIGHBORS = { # part fully covers these neighbours (unioned with their boxes)
    'l_arm': ['l_hand'], 'r_arm': ['r_hand'], 'l_lower_arm': ['l_hand'], 'r_lower_arm': ['r_hand'], 'lower_leg': ['foot'],
}
MID_NEIGHBORS = { # part reaches (neighbour, frac) into that neighbour (0.5 = center, 1.0 = full). hand: seg box 1.25 only
    'foot': [('lower_leg', 0.75)],
}
MID_BOTH_AXES = () # these reach into the neighbour on both axes
SHOULDER_UP = 0.4 # upper_arm / arm push their top edge up by this fraction of the box height to show the shoulder
SHOULDER_UP_KPT = 0.15 # same for a keypoint fallback box: its top is already the shoulder joint, so it needs far less
SHOULDER_PARTS = ('l_upper_arm', 'r_upper_arm', 'l_arm', 'r_arm')
UPPER_ARM_SIDE = 0.25 # upper_arm widens left and right by this fraction of its width each side
VIS_SKIP = ('ubody', 'lbody', 'l_arm', 'r_arm') # big boxes left out of the overview
VIS_COLORS = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--img_dir', type=str, dest='img_dir', default='images')
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args


def union(box, other):
    return [min(box[0], other[0]), min(box[1], other[1]), max(box[2], other[2]), max(box[3], other[3])]


def extend_into(box, neighbor, frac, both=False):
    # extend box toward the neighbour, reaching frac of the way from the neighbour's near edge to its far edge
    # (0.5 = neighbour center). both=False: only the axis the centers are further apart on; both=True: both axes
    x0, y0, x1, y1 = box
    nx0, ny0, nx1, ny1 = neighbor
    dx, dy = (nx0 + nx1 - x0 - x1) / 2, (ny0 + ny1 - y0 - y1) / 2
    if both or abs(dx) >= abs(dy):
        x1, x0 = (max(x1, nx0 + frac * (nx1 - nx0)), x0) if dx > 0 else (x1, min(x0, nx1 - frac * (nx1 - nx0)))
    if both or abs(dy) > abs(dx):
        y1, y0 = (max(y1, ny0 + frac * (ny1 - ny0)), y0) if dy > 0 else (y1, min(y0, ny1 - frac * (ny1 - ny0)))
    return [x0, y0, x1, y1]


def min_thickness(box, ratio):
    # raise the short side of an xyxy box to ratio * long side, keeping the center
    x0, y0, x1, y1 = box
    s = ratio * max(x1 - x0, y1 - y0)
    if x1 - x0 < s:
        c = (x0 + x1) / 2; x0, x1 = c - s / 2, c + s / 2
    if y1 - y0 < s:
        c = (y0 + y1) / 2; y0, y1 = c - s / 2, c + s / 2
    return [x0, y0, x1, y1]


def clip_crop_save(box, img, save_path):
    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
    x1, y1 = min(int(box[2]), img.shape[1]), min(int(box[3]), img.shape[0])
    cv2.imwrite(save_path, img[y0:y1, x0:x1])
    return (x0, y0, x1, y1)


def main():
    args = parse_args()
    save_path = osp.join(args.root_path, 'parts_crop') # crops next to the source dir, flat filenames
    os.makedirs(osp.join(save_path, 'bbox'), exist_ok=True)

    with open(osp.join(args.root_path, 'segs', 'palette.json')) as f:
        name_to_label = {n: i for i, n in enumerate(json.load(f)['name'])}
    part_labels = {part: [name_to_label[n] for n in names] for part, names in PARTS.items()}

    frame_idx_list = sorted(int(osp.basename(x)[:-len('_seg.npy')]) for x in glob(osp.join(args.root_path, 'segs', '*_seg.npy')))
    for frame_idx in frame_idx_list:
        # [1] load image, seg label map and whole-body keypoints
        img = cv2.imread(osp.join(args.root_path, args.img_dir, str(frame_idx) + '.png'))
        seg = np.load(osp.join(args.root_path, 'segs', str(frame_idx) + '_seg.npy'))
        with open(osp.join(args.root_path, 'keypoints_whole_body', str(frame_idx) + '.json')) as f:
            kpt = np.array(json.load(f), dtype=np.float32).reshape(-1, 3)

        # [2] xyxy box of each seg part, extended 1.25
        boxes = {}
        for part, labels in part_labels.items():
            ys, xs = np.nonzero(np.isin(seg, labels))
            if len(xs) < MIN_PART_PIXEL:
                print('frame %d: %s has %d seg pixels. skip.' % (frame_idx, part, len(xs)))
                continue
            b = get_bbox(np.stack([xs, ys], 1).astype(np.float32), np.ones(len(xs)), extend_ratio=PART_RATIO.get(part, EXTEND_RATIO))
            boxes[part] = [b[0], b[1], b[0] + b[2], b[1] + b[3]]

        # [2-b] arm and leg parts the seg missed: box from the keypoints, extended 1.25 then thickened. an arm whose upper or
        # lower arm has no seg pixels is only its hand pixels, so it counts as missing too
        for side in ('l', 'r'):
            if side + '_upper_arm' not in boxes or side + '_lower_arm' not in boxes:
                boxes.pop(side + '_arm', None)
        from_kpt = set()
        for part, idx in {**ARM_KPTS, **LEG_KPTS}.items(): # legs
            if part in boxes and part != 'lbody': # lbody: a dress is upper clothing and its lower-clothing seg is only the hem, so the seg box
                continue                          # misses the legs. always union it with the hip-to-toe keypoint box (a no-op on trousers)
            valid = (kpt[idx, 2] > KPT_CONF).astype(np.float32)
            if valid.sum() < 2:
                print('frame %d: %s has fewer than 2 confident joints. skip.' % (frame_idx, part))
                continue
            b = get_bbox(kpt[idx, :2], valid, extend_ratio=1.25)
            b = min_thickness([b[0], b[1], b[0] + b[2], b[1] + b[3]], ARM_THICKNESS)
            if part in boxes:
                boxes[part] = union(boxes[part], b)
            else:
                boxes[part] = b
                from_kpt.add(part)
                print('frame %d: %s from %d keypoints' % (frame_idx, part, int(valid.sum())))

        # [3] legs: split the lbody box vertically into overlapping upper_leg / lower_leg
        if 'lbody' in boxes:
            lx0, ly0, lx1, ly1 = boxes['lbody']
            for name, (t, b) in LEG_PIECES.items():
                boxes[name] = [lx0, ly0 + (ly1 - ly0) * t, lx1, ly0 + (ly1 - ly0) * b]

        # [4] overlap: a part fully covers its UNION neighbours and reaches the middle of its MID neighbours
        base = dict(boxes)
        for part, neighbors in UNION_NEIGHBORS.items():
            for nb in neighbors:
                if part in base and nb in base:
                    boxes[part] = union(boxes[part], base[nb])
        for part, neighbors in MID_NEIGHBORS.items():
            for nb, frac in neighbors:
                if part in base and nb in base:
                    boxes[part] = extend_into(boxes[part], base[nb], frac, both=part in MID_BOTH_AXES)

        # [5] upper_arm / arm: push the top edge up to include the shoulder, then upper_arm reaches as high as its arm
        for part in SHOULDER_PARTS:
            if part in boxes:
                boxes[part][1] -= (SHOULDER_UP_KPT if part in from_kpt else SHOULDER_UP) * (boxes[part][3] - boxes[part][1])
        for side in ('l', 'r'):
            if side + '_upper_arm' in boxes and side + '_arm' in boxes and side + '_upper_arm' not in from_kpt: # a seg upper arm starts under the sleeve; a keypoint one already starts at the shoulder
                boxes[side + '_upper_arm'][1] = min(boxes[side + '_upper_arm'][1], boxes[side + '_arm'][1])
        for part in ('l_upper_arm', 'r_upper_arm'):
            if part in boxes:
                w = boxes[part][2] - boxes[part][0]
                boxes[part][0] -= UPPER_ARM_SIDE * w
                boxes[part][2] += UPPER_ARM_SIDE * w

        vis = img.copy()
        for i, (part, box) in enumerate(boxes.items()):
            xyxy = clip_crop_save(box, img, osp.join(save_path, str(frame_idx) + '_' + part + '.png'))
            with open(osp.join(save_path, 'bbox', str(frame_idx) + '_' + part + '.json'), 'w') as f:
                json.dump([xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]], f) # xywh
            if part not in VIS_SKIP:
                cv2.rectangle(vis, xyxy[:2], xyxy[2:], VIS_COLORS[i % len(VIS_COLORS)], 2)
        cv2.imwrite(osp.join(save_path, str(frame_idx) + '_vis.png'), vis)
    print('done: %d frames -> %s' % (len(frame_idx_list), save_path))


if __name__ == '__main__':
    main()