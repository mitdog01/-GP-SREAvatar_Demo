import numpy as np
import os
import os.path as osp
from glob import glob
import json
import shutil
import sys
import copy
import argparse
import torch

cur_dir = osp.dirname(os.path.abspath(__file__))
root_dir = osp.join(cur_dir, '..', '..')
sys.path.insert(0, osp.join(root_dir, 'main'))
sys.path.insert(0, osp.join(root_dir, 'common'))
from utils.smflix import smflix

# A generated video does not follow its driving motion exactly (SCAIL-2 more so than MimicMotion), and
# fix_foot_pose.py refits only the ankles. This refits every per-frame pose of the split with
# main/fit_wo_id_opt.py (2D keypoints + depth, identity fixed), starting from the split's own
# smplx_optimized. Needs keypoints_whole_body and depths, so it runs after sapiens.
# The pre-fit parameters are kept in smplx_params_init and are always the starting point, so a re-run
# never fits on top of its own output.

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--itr_opt_num', type=int, dest='itr_opt_num') # default: main/config.py
    parser.add_argument('--end_epoch', type=int, dest='end_epoch', default=2) # 3 (config.py) barely improves over 2 on the worst frames
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args

args = parse_args()
root_path = args.root_path.rstrip('/\\')
split_name = osp.basename(root_path)
subject_id = osp.basename(osp.dirname(root_path))
opt_path = osp.join(root_path, 'smplx_optimized')
init_path = osp.join(opt_path, 'smplx_params_init')

# keep the pre-fit parameters
if not osp.isdir(init_path):
    shutil.copytree(osp.join(opt_path, 'smplx_params'), init_path)
frame_idx_list = sorted([int(osp.basename(x)[:-5]) for x in glob(osp.join(init_path, '*.json'))])

# load ID information
with open(osp.join(root_path, '..', 'captured', 'smplx_optimized', 'shape_param.json')) as f:
    smplx_shape = torch.FloatTensor(json.load(f)).cuda().view(1,-1)
with open(osp.join(root_path, '..', 'captured', 'smplx_optimized', 'face_offset.json')) as f:
    face_offset = torch.FloatTensor(json.load(f)).cuda().view(1,-1,3)
with open(osp.join(root_path, '..', 'captured', 'smplx_optimized', 'joint_offset.json')) as f:
    joint_offset = torch.FloatTensor(json.load(f)).cuda().view(1,-1,3)
with open(osp.join(root_path, '..', 'captured', 'smplx_optimized', 'betas_head.json')) as f:
    betas_head = torch.FloatTensor(json.load(f)).cuda().view(1,-1)

# smplx_init for fit_wo_id_opt.py. prepare_video.py saves trans as a 'vertices + trans' offset, while the
# fitting puts the root joint at trans, so add the root joint position (fit_wo_id_opt.py:105-107)
print('write smplx_init')
smplx_layer = copy.deepcopy(smflix.layer).cuda()
os.makedirs(osp.join(root_path, 'smplx_init'), exist_ok=True)
for frame_idx in frame_idx_list:
    with open(osp.join(init_path, str(frame_idx) + '.json')) as f:
        param = json.load(f)
    p = {k: torch.FloatTensor(v).cuda().view(1,-1) for k,v in param.items()}
    with torch.no_grad():
        output = smplx_layer(global_orient=p['root_pose'], body_pose=p['body_pose'], jaw_pose=p['jaw_pose'], leye_pose=p['leye_pose'], reye_pose=p['reye_pose'],
                            left_hand_pose=p['lhand_pose'], right_hand_pose=p['rhand_pose'], expression=p['expr'],
                            betas=smplx_shape, betas_head=betas_head, face_offset=face_offset, joint_offset=joint_offset)
    root_cam = output.joints[0, smflix.kpt['idx'], :][smflix.kpt['root_idx'], :]
    param['trans'] = (p['trans'][0] + root_cam).tolist()
    param['eyelid'] = [0., 0.]
    param['shape'] = smplx_shape.view(-1).tolist()
    with open(osp.join(root_path, 'smplx_init', str(frame_idx) + '.json'), 'w') as f:
        json.dump(param, f)

# fit
cmd = 'python fit_wo_id_opt.py --subject_id ' + subject_id + ' --split ' + split_name + ' --end_epoch ' + str(args.end_epoch)
if args.itr_opt_num is not None:
    cmd += ' --itr_opt_num ' + str(args.itr_opt_num)
result_path = osp.join(root_dir, 'output', 'result', subject_id, 'smplx_optimized')
shutil.rmtree(result_path, ignore_errors=True)
os.chdir(osp.join(root_dir, 'main'))
print(cmd)
if os.system(cmd) != 0:
    print('something bad happened when running fit_wo_id_opt.py. terminate the script.')
    sys.exit(1)
os.chdir(cur_dir)

# replace the split's parameters and meshes with the fitted ones
for name in ('smplx_params', 'meshes'):
    shutil.rmtree(osp.join(opt_path, name), ignore_errors=True)
    shutil.move(osp.join(result_path, name), osp.join(opt_path, name))
with open(osp.join(opt_path, 'fit_pose.json'), 'w') as f:
    json.dump({'itr_opt_num': args.itr_opt_num, 'end_epoch': args.end_epoch, 'frame_num': len(frame_idx_list)}, f)
print('fitted %d frames' % len(frame_idx_list))