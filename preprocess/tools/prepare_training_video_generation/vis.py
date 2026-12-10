import torch
import numpy as np
import cv2
import json
import os
import os.path as osp
from glob import glob
from tqdm import tqdm
import matplotlib
from pytorch3d.io import load_ply
import argparse

import sys
cur_dir = osp.dirname(os.path.abspath(__file__))
root_dir = osp.join(cur_dir, '..', '..')
sys.path.insert(0, osp.join(root_dir, 'main'))
sys.path.insert(0, osp.join(root_dir, 'common'))
from utils.vis import render_mesh
from utils.smflix import smflix
from pytorch3d.renderer import TexturesUV

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args

args = parse_args()
root_path = args.root_path
img_path_list = glob(osp.join(root_path, 'images', '*.png'))
frame_idx_list = sorted([int(osp.basename(x)[:-4]) for x in img_path_list])
img_height, img_width = cv2.imread(img_path_list[0]).shape[:2]

asset_path = osp.join(root_dir, '..', 'assets', 'texture')
tex_map = cv2.imread(osp.join(asset_path, 'smflix_wo_teeth.png')) # keep BGR: render_mesh blends with a BGR bkg and cv2 writes BGR
if tex_map is None: # the texture only colours the overlay; without it the mesh renders flat grey
    print('warning: %s is missing, rendering the mesh without a texture' % osp.join(asset_path, 'smflix_wo_teeth.png'))
    tex_map = np.full((1024, 1024, 3), 200, dtype=np.uint8)
uv = np.load(osp.join(asset_path, 'smplx_uv', 'smflix_wo_teeth.npz'))['uv_coordinates'].astype(np.float32)
assert len(uv) == len(smflix.face)*3, 'uv/face mismatch: %d uvs for %d faces' % (len(uv), len(smflix.face))
textures = TexturesUV(maps=torch.FloatTensor(tex_map).cuda()[None]/255., \
                      faces_uvs=torch.arange(len(uv)).cuda().reshape(1,-1,3), \
                      verts_uvs=torch.FloatTensor(uv).cuda()[None])

driving_path_list = []
motion_path = osp.join(cur_dir, osp.basename(root_path.rstrip('/')).replace('generated', 'motion'))
if osp.isdir(osp.join(motion_path, 'images')):
    driving_idx_list = sorted([int(osp.basename(x)[:-5]) for x in glob(osp.join(motion_path, 'smplx_params', '*.json'))])
    driving_path_list = [osp.join(motion_path, 'images', str(x) + '.png') for x in driving_idx_list]
    print('driving video: %s (%d frames)' % (motion_path, len(driving_path_list)))

# render smplx meshes
os.makedirs(osp.join(root_path, 'smplx_optimized', 'renders'), exist_ok=True)
panel_num = 4 if driving_path_list else 3
video_save = cv2.VideoWriter(osp.join(root_path, 'smplx_optimized.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (img_width*panel_num, img_height))
for frame_idx in tqdm(frame_idx_list):
    img = cv2.imread(osp.join(root_path, 'images', str(frame_idx) + '.png'))
    vert, _ = load_ply(osp.join(root_path, 'smplx_optimized', 'meshes', str(frame_idx) + '.ply'))
    with open(osp.join(root_path, 'cam_params', str(frame_idx) + '.json')) as f:
        cam_param = json.load(f)

    render = render_mesh(vert.numpy(), smflix.face, {'focal': cam_param['focal'], 'princpt': cam_param['princpt']}, img, 1.0, textures).astype(np.uint8)
    cv2.imwrite(osp.join(root_path, 'smplx_optimized', 'renders', str(frame_idx) + '.jpg'), render)

    overlay = cv2.addWeighted(render, 0.5, img, 0.5, 0)

    frame = np.concatenate((img, render, overlay),1)
    if frame_idx < len(driving_path_list):
        driving = cv2.resize(cv2.imread(driving_path_list[frame_idx]), (img_width, img_height))
        frame = np.concatenate((driving, frame),1)
    elif driving_path_list:
        frame = np.concatenate((np.zeros_like(img), frame),1)
    frame = cv2.putText(frame, str(frame_idx), (int(img_width*0.1), int(img_height*0.1)), cv2.FONT_HERSHEY_PLAIN, 2.0, (0,0,255), 3)
    video_save.write(frame)
video_save.release()

