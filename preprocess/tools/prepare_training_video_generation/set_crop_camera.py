import argparse
import json
import os
import os.path as osp
import cv2
import torch
from glob import glob

# the face video is LivePortrait animating a crop of the captured image, so its camera is
# the captured camera seen through the crop box and nothing about it has to be estimated. run_smflix.py
# instead puts the principal point at the center of its own detection bbox. that is close enough for a
# full body shot but badly wrong for an off-center face crop, where the real principal point falls far
# outside the frame: SMFLIX compensates with a much smaller focal and a closer translation, which lands
# the head roughly right and leaves the body too big and too high.

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path') # the generated_face_* split
    parser.add_argument('--captured_path', type=str, dest='captured_path')
    parser.add_argument('--bbox_path', type=str, dest='bbox_path') # default: the face_crops box
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args

args = parse_args()
root_path = args.root_path
captured_path = args.captured_path if args.captured_path else osp.join(root_path, '..', 'captured')

# a source cropped tighter than face_crops sees a smaller window of the captured image, so it needs its
# own box: the face_crops one would leave the focal too small and the principal point far off
bbox_path = args.bbox_path if args.bbox_path else osp.join(captured_path, 'face_crops', 'bbox', '0.json')
with open(bbox_path) as f:
    bbox = json.load(f) # xywh in the captured image. captured is a single image
with open(osp.join(captured_path, 'cam_params', '0.json')) as f:
    cam_param = json.load(f)

img_path_list = glob(osp.join(root_path, 'images', '*.png'))
assert img_path_list, 'No images found in ' + root_path
img_height, img_width = cv2.imread(img_path_list[0]).shape[:2] # LivePortrait resizes the crop

# the crop is a fixed window, so every frame of the split shares one camera
scale_x, scale_y = img_width / bbox[2], img_height / bbox[3]
focal = [cam_param['focal'][0] * scale_x, cam_param['focal'][1] * scale_y]
princpt = [(cam_param['princpt'][0] - bbox[0]) * scale_x, (cam_param['princpt'][1] - bbox[1]) * scale_y]
print('focal %s princpt %s' % (focal, princpt))

# run_smflix.py drops a frame it cannot detect a human in before writing either file, and dataset.py takes
# its frame list from cam_params while reading the pose from smplx_init. so follow smplx_init rather than
# the images, or an undetected frame leaves a cam_params entry with no pose and dataset.py raises KeyError
frame_idx_list = sorted([int(osp.basename(x)[:-5]) for x in glob(osp.join(root_path, 'smplx_init', '*.json'))])
assert frame_idx_list, 'No smplx_init found in ' + root_path

os.makedirs(osp.join(root_path, 'cam_params'), exist_ok=True)
for frame_idx in frame_idx_list:
    with open(osp.join(root_path, 'cam_params', str(frame_idx) + '.json'), 'w') as f:
        json.dump({'R': torch.eye(3).float().tolist(), 't': torch.zeros((3)).float().tolist(), \
                'focal': focal, 'princpt': princpt}, f) # follow run_smflix.py
for cam_path in glob(osp.join(root_path, 'cam_params', '*.json')): # heal splits written before this fix
    if osp.isfile(osp.join(root_path, 'smplx_optimized', 'smplx_params', osp.basename(cam_path))):
        continue # a fitted frame without smplx_init is a merged one (HyPlaneHead orbit, run_hyplane.py): its camera is not ours to delete
    if int(osp.basename(cam_path)[:-5]) not in frame_idx_list:
        os.remove(cam_path)
print('%d of %d frames done' % (len(frame_idx_list), len(img_path_list)))