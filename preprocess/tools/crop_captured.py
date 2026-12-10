"""Crop each input image to its person and save it as $SUBJECT/captured/images/0.png, where $SUBJECT is the
directory the image lives in.

The bbox logic is NeuMan/prepare_captured_test_imgs.py's: the highest-scoring Faster R-CNN box, set to a 0.75
aspect ratio and extended by 1.25, then clipped to the image. It is written next to the crop as 0_bbox_orig.json
(xywh in the original image) together with img_shape_orig.json, the same layout that script writes.

Usage (from preprocess/tools):
    python crop_captured.py IMG [IMG ...]
"""
import numpy as np
import cv2
import os
import os.path as osp
import json
import torch
from torchvision import transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn

import sys
cur_dir = osp.dirname(os.path.abspath(__file__))
root_dir = osp.join(cur_dir, '..')
sys.path.insert(0, osp.join(root_dir, 'main'))
sys.path.insert(0, osp.join(root_dir, 'common'))
from utils.preprocessing import get_bbox, set_aspect_ratio, get_patch_img

def get_one_box(det_output):
    max_score = 0
    max_bbox = None

    for i in range(det_output['boxes'].shape[0]):
        bbox = det_output['boxes'][i]
        score = det_output['scores'][i]
        if float(score) > max_score:
            max_bbox = [float(x) for x in bbox]
            max_score = score

    return max_bbox

def sanitize_bbox(bbox, img_height, img_width):
    xmin, ymin, width, height = bbox
    xmin = max(xmin, 0)
    ymin = max(ymin, 0)
    xmax = min(xmin+width,img_width-1)
    ymax = min(ymin+height,img_height-1)
    bbox = np.array([xmin, ymin, xmax-xmin, ymax-ymin], dtype=np.float32)
    return bbox

# get path
img_path_list = [osp.abspath(x) for x in sys.argv[1:]]
assert len(img_path_list) > 0, "Please give at least one image."

# initialize human detector
det_model = fasterrcnn_resnet50_fpn(pretrained=True).cuda().eval()
det_transform = T.Compose([T.ToTensor()])

for img_path in img_path_list:

    save_path = osp.join(osp.dirname(img_path), 'captured', 'images')
    if osp.isfile(osp.join(save_path, '0.png')):
        print('skip ' + img_path + ': ' + osp.join(save_path, '0.png') + ' is already there')
        continue

    # load image
    img = cv2.imread(img_path)
    img_height, img_width = img.shape[:2]

    # prepare bbox
    det_input = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    det_input = det_transform(img).cuda()
    det_output = det_model([det_input])[0]
    bbox = get_one_box(det_output) # xyxy
    bbox = np.array([bbox[0], bbox[1], bbox[2]-bbox[0], bbox[3]-bbox[1]], dtype=np.float32) # xywh

    # crop human
    bbox = set_aspect_ratio(bbox, aspect_ratio=0.75, extend_ratio=1.25)
    bbox = sanitize_bbox(bbox, img_height, img_width)
    bbox = [int(x) for x in bbox]
    resize_shape = (bbox[3], bbox[2])
    img, _, _ = get_patch_img(img, bbox, resize_shape)

    # save cropped image, bbox for the crop, and the original image information
    os.makedirs(save_path, exist_ok=True)
    cv2.imwrite(osp.join(save_path, '0.png'), img)
    with open(osp.join(save_path, '0_bbox_orig.json'), 'w') as f:
        json.dump(bbox, f)
    with open(osp.join(save_path, 'img_shape_orig.json'), 'w') as f:
        json.dump([img_height, img_width], f)
    print(img_path, '->', osp.join(save_path, '0.png'), bbox)