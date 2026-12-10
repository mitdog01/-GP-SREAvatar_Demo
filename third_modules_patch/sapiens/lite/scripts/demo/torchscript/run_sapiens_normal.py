import os
import os.path as osp
from glob import glob
import json
import numpy as np
import cv2
import argparse
import shutil
from sapiens_util import get_frame_idx, clear_dir, remove, copy_files, move_files, run

def make_video(video_output_path, output_path):
    frame_idx_list = sorted([get_frame_idx(x) for x in glob(osp.join(output_path, '*.png'))])
    img_height, img_width = cv2.imread(osp.join(output_path, str(frame_idx_list[0]) + '.png')).shape[:2]
    video = cv2.VideoWriter(video_output_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (img_width, img_height))
    for frame_idx in frame_idx_list:
        frame = cv2.imread(osp.join(output_path, str(frame_idx) + '.png'))
        frame = cv2.putText(frame, str(frame_idx), (int(img_width*0.1), int(img_height*0.1)), cv2.FONT_HERSHEY_PLAIN, 2.0, (0,0,255), 3)
        video.write(frame.astype(np.uint8))
    video.release()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--vis_format', type=str, dest='vis_format')
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    assert args.vis_format, "Please set vis_format."
    return args

args = parse_args()
root_path = args.root_path
RUN_ID = os.environ.get('SAPIENS_RUN_ID', '')  # per-run suffix (set by run_captured/run_generated/run_test) so that concurrent pipelines do not share these folders
input_path = './input' + RUN_ID
output_path = './output_normal' + RUN_ID
output_mask_path = './output_seg' + RUN_ID
vis_format = args.vis_format
os.makedirs(input_path, exist_ok=True)
os.makedirs(output_mask_path, exist_ok=True)
os.makedirs(output_path, exist_ok=True)

# prepare input images
clear_dir(input_path)
copy_files(osp.join(root_path, 'images', '*'), input_path)
frame_idx_list = sorted([get_frame_idx(x) for x in glob(osp.join(input_path, '*.png'))])

# copy binary masks from segment anything. this gives better results than using seg.sh
clear_dir(output_mask_path)
for i in frame_idx_list:
    mask = cv2.imread(osp.join(root_path, 'masks', str(i) + '.png'))[:,:,0] > 0
    np.save(osp.join(output_mask_path, str(i) + '.npy'), mask)

# normal
clear_dir(output_path)
run('normal', RUN_ID)
os.makedirs(osp.join(root_path, 'normals'), exist_ok=True)
if vis_format == 'image':
    move_files(osp.join(output_path, '*'), osp.join(root_path, 'normals'))
    for i in frame_idx_list:
        shutil.copyfile(osp.join(output_mask_path, str(i) + '.npy'), osp.join(root_path, 'normals', str(i) + '_mask.npy'))
else:
    make_video(osp.join(root_path, 'normals.mp4'), output_path)
    move_files(osp.join(output_path, '*.npy'), osp.join(root_path, 'normals'))
    for i in frame_idx_list:
        shutil.copyfile(osp.join(output_mask_path, str(i) + '.npy'), osp.join(root_path, 'normals', str(i) + '_mask.npy'))
remove(input_path, output_path, output_mask_path)  # per-run folders, remove when done
