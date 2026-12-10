import argparse
import os
import os.path as osp
import torch
import numpy as np
import json
import cv2
from glob import glob
from tqdm import tqdm
from config import cfg
from base import Tester
from utils.smflix import smflix
from utils.preprocessing import set_aspect_ratio, get_patch_image

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')
    parser.add_argument('--test_epoch', type=str, dest='test_epoch')
    parser.add_argument('--motion_path', type=str, dest='motion_path')
    args = parser.parse_args()

    assert args.subject_id, "Please set subjects ID"
    assert args.test_epoch, 'Test epoch is required.'
    assert args.motion_path, 'Motion path for the animation is required.'
    return args

def main():
    # argument parse and create log
    args = parse_args()
    # the avatar: trained here (output/model_dump/<subject_id>), or a downloaded one (<repo>/avatars/<subject_id>)
    snapshot_name = 'snapshot_%d.pth' % int(args.test_epoch)
    model_dir = osp.join(cfg.root_dir, '..', 'avatars', args.subject_id)
    if osp.isfile(osp.join(cfg.model_dir, args.subject_id, snapshot_name)) or not osp.isfile(osp.join(model_dir, snapshot_name)):
        model_dir = None
    cfg.set_args(args.subject_id, model_dir=model_dir)

    tester = Tester(args.test_epoch)

    # set dummy data, which will be replaced with data from checkpoint
    smflix.set_id_info(None, None, None, None)
    smflix.set_texture(None, None, None)
    tester._make_model()
    model = tester.model.module

    # the motion: the output folder of pose_track/run.py (images/, cam_params/ and the SMFLIX parameters in smplx_init/)
    motion_path = args.motion_path
    motion_name = osp.basename(osp.normpath(motion_path))
    param_path = osp.join(motion_path, 'smplx_init')
    if not osp.isdir(param_path):
        param_path = osp.join(motion_path, 'smplx', 'params') # layout of the original PERSONA motions
    frame_idx_list = sorted([int(osp.basename(x)[:-5]) for x in glob(osp.join(param_path, '*.json'))])
    assert frame_idx_list, 'No smplx_init/*.json in ' + motion_path + '. Run pose_track/run.py on the motion first.'
    render_shape = cv2.imread(osp.join(motion_path, 'images', str(frame_idx_list[0]) + '.png')).shape[:2]

    # load reference image (the captured image of the subject, when its preprocessed data is here)
    img_ref_path = osp.join('..', 'data', 'subjects', cfg.subject_id, 'captured', 'images', '0.png')
    if osp.isfile(img_ref_path):
        img_ref = cv2.imread(img_ref_path)
        bbox = set_aspect_ratio(np.array([0,0,img_ref.shape[1],img_ref.shape[0]], dtype=np.float32), extend_ratio=1.5, aspect_ratio=img_ref.shape[1]/img_ref.shape[0])
        img_ref, _, _ = get_patch_image(img_ref, bbox, (render_shape[0], int(img_ref.shape[1]/img_ref.shape[0]*render_shape[0])), bordervalue=(255,255,255))
    else:
        img_ref = np.zeros((render_shape[0], 0, 3), dtype=np.uint8)

    video_path = osp.join(cfg.result_dir, cfg.subject_id + '_' + motion_name + '.mp4')
    video_out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (img_ref.shape[1]+render_shape[1], render_shape[0]))
    for frame_idx in tqdm(frame_idx_list):

        with open(osp.join(motion_path, 'cam_params', str(frame_idx) + '.json')) as f:
            cam_param = {k: torch.FloatTensor(v).cuda() for k,v in json.load(f).items()}
        with open(osp.join(param_path, str(frame_idx) + '.json')) as f:
            smplx_param = {k: torch.FloatTensor(v).cuda().view(-1) for k,v in json.load(f).items()}
        smplx_param.setdefault('eyelid', torch.zeros(2).float().cuda()) # pose_track motions carry no eyelid. keep the eyes open

        # forward
        with torch.no_grad():
            asset, asset_refined, offset, vert_neutral_pose, vert = model.persona(smplx_param, cam_param)
            render_refined = model.gaussian_renderer(asset_refined, render_shape, cam_param)
            render_refined = (render_refined['img'].cpu().numpy().transpose(1,2,0)[:,:,::-1]*255).copy().astype(np.uint8)
        
        # write frame
        out = np.concatenate((img_ref, render_refined),1).astype(np.uint8)
        out = cv2.putText(out, str(frame_idx), (int(out.shape[1]*0.025), int(out.shape[0]*0.1)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 1, 2)
        video_out.write(out)
    
    video_out.release()
    print('saved ' + video_path)
    
if __name__ == "__main__":
    main()
