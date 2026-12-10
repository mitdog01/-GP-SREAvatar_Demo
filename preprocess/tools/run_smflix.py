import os
import os.path as osp
import sys
from glob import glob
import json
import argparse
import numpy as np
import cv2
import torch
import torchvision.transforms as transforms
from tqdm import tqdm
import lightning
from ultralytics import YOLO
from pytorch3d.transforms import matrix_to_axis_angle

# this script lives outside SMFLIX so that reinstalling the module does not wipe it, but its imports and the asset
# paths below are relative to the module, so enter it before importing
smflix_path = osp.join(osp.dirname(osp.abspath(__file__)), 'SMFLIX')
sys.path.insert(0, smflix_path)
os.chdir(smflix_path) # root_path is absolute, so the outputs are unaffected

from models.pipeline.smflixnet import SMFLIXNet
from utils.general_utils import ConfigDict, add_extra_cfgs
from utils.demo_utils import MESH_FOCAL, process_bbox, generate_patch_image

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args

args = parse_args()
root_path = args.root_path
os.makedirs(osp.join(root_path, 'cam_params'), exist_ok=True)
os.makedirs(osp.join(root_path, 'smplx_init'), exist_ok=True)
os.makedirs(osp.join(root_path, 'smflix_init'), exist_ok=True)

# load SMFLIXNet. the backbone weights come from the checkpoint below, so cfg.BACKBONE.backbone_ckpt
# (vitpose) is never read: ViT._init_backbone() is not called from __init__.
meta_cfg = add_extra_cfgs(ConfigDict(model_config_path=osp.join('configs', 'infer.yaml')))
lightning.fabric.seed_everything(10)
torch.set_float32_matmul_precision('high')
smflixnet = SMFLIXNet(meta_cfg)
state = torch.load('./pretrained_models/smflixnet.pt', map_location='cpu', weights_only=True)
smflixnet.backbone.load_state_dict(state['backbone'], strict=False)
smflixnet.head.load_state_dict(state['head'], strict=False)
smflixnet = smflixnet.eval().cuda()

# load human detector
detector = YOLO('./pretrained_models/yolov8x.pt')
transform = transforms.ToTensor()

# run SMFLIX
img_path_list = glob(osp.join(root_path, 'images', '*.png'))
frame_idx_list = sorted([int(osp.basename(x)[:-4]) for x in img_path_list])
assert frame_idx_list, 'No images found in ' + osp.join(root_path, 'images')
shape_list, betas_head_list = [], []
for frame_idx in tqdm(frame_idx_list):

    # load image. follow demo.py of SMFLIX and feed the RGB image to both the detector and the network
    img_path = osp.join(root_path, 'images', str(frame_idx) + '.png')
    original_img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB).astype(np.float32)
    img_height, img_width = original_img.shape[:2]

    # detect human and run the network on the first usable detection
    yolo_bbox = detector.predict(original_img, device='cuda', classes=0, conf=0.5, save=False, verbose=False)[0].boxes.xyxy.detach().cpu().numpy()
    bbox, outputs = None, None
    for bbox_id in range(len(yolo_bbox)):
        bbox_xywh = np.zeros((4))
        bbox_xywh[0] = yolo_bbox[bbox_id][0]
        bbox_xywh[1] = yolo_bbox[bbox_id][1]
        bbox_xywh[2] = abs(yolo_bbox[bbox_id][2] - yolo_bbox[bbox_id][0])
        bbox_xywh[3] = abs(yolo_bbox[bbox_id][3] - yolo_bbox[bbox_id][1])
        bbox = process_bbox(bbox=bbox_xywh, img_width=img_width, img_height=img_height, input_img_shape=[256,256], ratio=1.25)
        if bbox is None: # degenerate detection. try the next one
            continue
        img_patch, _, _ = generate_patch_image(cvimg=original_img, bbox=bbox, scale=1.0, rot=0.0, do_flip=False, out_shape=[256,256])
        img_patch = transform(img_patch.astype(np.float32))/255
        img_patch = img_patch[None,:,:,:].cuda()
        with torch.no_grad():
            outputs = smflixnet(img_patch)
        break
    if outputs is None: # no human. skip the frame like SMPLest-X did
        continue
    body_param, flame_param = outputs['body_param'], outputs['flame_param']

    # the head bakes a fixed R = diag(-1,-1,1) into pd_cam (smflix_head.get_full_proj), so applying it to
    # the translation is just negating x/y. after this pd_cam is [I | tvec] in OpenCV camera space and
    # tvec is directly usable as 'vertices + tvec'. follow demo.py of SMFLIX
    pd_cam = outputs['pd_cam']
    pd_cam[:,:2,3] *= -1
    pd_cam[:,:3,:3] = torch.eye(3, device=pd_cam.device, dtype=pd_cam.dtype)

    # save camera parameter. the network sees the bbox as a 256x256 crop, so the same projection on the
    # full image has focal MESH_FOCAL * bbox_wh / 2 centered on the bbox
    focal = [float(MESH_FOCAL * bbox[2] / 2.), float(MESH_FOCAL * bbox[3] / 2.)]
    princpt = [float(bbox[0] + bbox[2] / 2.), float(bbox[1] + bbox[3] / 2.)]
    with open(osp.join(root_path, 'cam_params', str(frame_idx) + '.json'), 'w') as f:
        json.dump({'R': torch.eye(3).float().tolist(), 't': torch.zeros((3)).float().tolist(), 'focal': focal, 'princpt': princpt}, f)

    # save smplx parameters. jaw_pose, eyelid and expr come from the face decoder, and the network does not
    # predict eye poses (smflix_head.py commented out eye_pose_params), so they stay zero
    root_pose = matrix_to_axis_angle(body_param['global_pose'][0]).cpu().numpy()
    body_pose = matrix_to_axis_angle(body_param['body_pose'][0]).cpu().numpy()
    lhand_pose = matrix_to_axis_angle(body_param['left_hand_pose'][0]).cpu().numpy()
    rhand_pose = matrix_to_axis_angle(body_param['right_hand_pose'][0]).cpu().numpy()
    jaw_pose = flame_param['jaw_params'][0].cpu().numpy()
    eyelid = flame_param['eyelid_params'][0].cpu().numpy() # [left, right]
    shape = body_param['shape'][0].cpu().numpy()
    expr = flame_param['expression_params'][0].cpu().numpy()
    trans = pd_cam[0,:3,3].cpu().numpy()
    with open(osp.join(root_path, 'smplx_init', str(frame_idx) + '.json'), 'w') as f:
        json.dump({'root_pose': root_pose.reshape(-1).tolist(), \
                'body_pose': body_pose.reshape(-1,3).tolist(), \
                'lhand_pose': lhand_pose.reshape(-1,3).tolist(), \
                'rhand_pose': rhand_pose.reshape(-1,3).tolist(), \
                'leye_pose': [0,0,0],\
                'reye_pose': [0,0,0],\
                'jaw_pose': jaw_pose.reshape(-1).tolist(), \
                'eyelid': eyelid.reshape(-1).tolist(), \
                'shape': shape.reshape(-1).tolist(), \
                'expr': expr.reshape(-1).tolist(),
                'trans': trans.reshape(-1).tolist()}, f)

    shape_list.append(body_param['shape'][0].cpu())
    betas_head_list.append(flame_param['shape_params'][0].cpu())

# save body and head shape parameters. they are identity parameters, so average them over the frames
with open(osp.join(root_path, 'smflix_init', 'shape.json'), 'w') as f:
    json.dump(torch.stack(shape_list).mean(0).tolist(), f)
with open(osp.join(root_path, 'smflix_init', 'betas_head.json'), 'w') as f:
    json.dump(torch.stack(betas_head_list).mean(0).tolist(), f)