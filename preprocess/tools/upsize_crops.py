"""Save an enlarged copy of every crop in <img_dir>/crop for SR tests: the long side goes to the next size in SIZES
above it (a long side already past the largest is capped there), aspect kept, bicubic.

Output: <img_dir>/crop_up/<same name>.png (the _vis.png overview is skipped). SUPIR test.py saves its result at the
input size, so feeding crop_up gives SR images of exactly these sizes.

Usage (from preprocess/tools):
    python upsize_crops.py --root_path $ROOT_PATH/captured [--img_dir crop_test]
"""
import argparse
import os
import os.path as osp
from glob import glob

import cv2

SIZES = (512, 1024) # long side below 512 -> 512, otherwise -> 1024


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--img_dir', type=str, dest='img_dir', default='images')
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args


def next_size(long_side):
    return next((s for s in SIZES if s > long_side), SIZES[-1])


def main():
    args = parse_args()
    crop_path = osp.join(args.root_path, args.img_dir, 'crop')
    save_path = osp.join(args.root_path, args.img_dir, 'crop_up')
    os.makedirs(save_path, exist_ok=True)

    for path in sorted(glob(osp.join(crop_path, '*.png'))):
        if path.endswith('_vis.png'):
            continue
        img = cv2.imread(path)
        h, w = img.shape[:2]
        # [1] long side -> next size, aspect kept
        scale = next_size(max(h, w)) / max(h, w)
        out = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(osp.join(save_path, osp.basename(path)), out)
        print('  %-16s %4d x %4d -> %4d x %4d' % (osp.basename(path)[:-4], w, h, out.shape[1], out.shape[0]))
    print('-> %s' % save_path)


if __name__ == '__main__':
    main()