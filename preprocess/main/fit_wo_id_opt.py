import argparse
import numpy as np
import cv2
from config import cfg
import torch
import torch.nn as nn
import json
import os
import os.path as osp
from utils.smflix import smflix
from glob import glob
from tqdm import tqdm
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_rotation_6d, rotation_6d_to_matrix, matrix_to_axis_angle
from base import Trainer
from utils.vis import render_mesh
from pytorch3d.io import save_ply

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')
    parser.add_argument('--split', type=str, dest='split', default='test')
    parser.add_argument('--face_only', dest='face_only', action='store_true') # for a face crop video
    parser.add_argument('--itr_opt_num', type=int, dest='itr_opt_num') # default: cfg.itr_opt_num
    parser.add_argument('--end_epoch', type=int, dest='end_epoch') # default: cfg.end_epoch
    parser.add_argument('--fix_expr', dest='fix_expr', action='store_true') # one expression shared by every frame (a video with a fixed face)
    parser.add_argument('--kpt_only', dest='kpt_only', action='store_true') # no depth loss: set_stage never reaches stage_itr
    args = parser.parse_args()
    assert args.subject_id, "Please set subjects ID"
    return args

def axis_angle_to_rotation_6d(x):
    return matrix_to_rotation_6d(axis_angle_to_matrix(x))

def rotation_6d_to_axis_angle(x):
    return matrix_to_axis_angle(rotation_6d_to_matrix(x))

def main():
    args = parse_args()
    cfg.set_args(args.subject_id, split=args.split)
    cfg.use_face3d_loss = args.face_only # run_realdenseface.py writes the targets
    if args.itr_opt_num is not None:
        cfg.itr_opt_num = args.itr_opt_num
    if args.end_epoch is not None:
        cfg.end_epoch = args.end_epoch
    if args.kpt_only:
        cfg.stage_itr = [cfg.itr_opt_num]

    # id_opt=False: identity (shape / face_offset / joint_offset) is fixed, only per-frame poses are fit
    trainer = Trainer()
    trainer._make_batch_generator()
    trainer._make_model(id_opt=False)
    
    id_root_path = osp.join('..', 'data', 'subjects', cfg.subject_id, 'captured', 'smplx_optimized')

    # take everything the face crop cannot see from the captured fit. this dict is also what the dataset
    # returns as data['smplx_param'], so it anchors the pose/mesh priors of model.py too
    if args.face_only:
        head_joint_idxs = [smflix.joint['name'].index(x)-1 for x in ('Neck', 'Head')] # body_pose does not have root joint
        with open(osp.join(id_root_path, 'smplx_params', '0.json')) as f: # captured is a single image
            captured_param = {k: torch.FloatTensor(v) for k,v in json.load(f).items()}
        for frame_idx in trainer.smplx_params.keys():
            init_param = trainer.smplx_params[frame_idx]
            head_pose = init_param['body_pose'][head_joint_idxs].clone() # the neck and the head keep their per-frame estimate
            for key in ['root_pose', 'lhand_pose', 'rhand_pose']:
                init_param[key] = captured_param[key].clone()
            init_param['body_pose'] = captured_param['body_pose'].clone()
            init_param['body_pose'][head_joint_idxs] = head_pose
            init_param['trans'] = captured_param['trans'].clone() # set_crop_camera.py makes this split's camera the captured one, so the captured translation lands the body exactly

        # eye pose comes from RealDenseFace and is not optimized. SMFLIX-Net leaves it at zero, and the
        # only signal the fitting has for it is the L_Eye/R_Eye keypoint, which marks the visible eye
        # centre while the model point sits on the eyeball surface -- that mismatch spins the eyes ~54 deg
        face3d = np.load(osp.join('..', 'data', 'subjects', cfg.subject_id, cfg.split, 'face3d_gt.npz'))
        eye_pose = {int(f): face3d['eye_pose'][i] for i, f in enumerate(face3d['frame_idx'])}
        for frame_idx in trainer.smplx_params.keys():
            trainer.smplx_params[frame_idx]['leye_pose'] = torch.FloatTensor(eye_pose[frame_idx][0])
            trainer.smplx_params[frame_idx]['reye_pose'] = torch.FloatTensor(eye_pose[frame_idx][1])

    # register initial smplx parameters
    smplx_params = {}

    for frame_idx in trainer.smplx_params.keys():
        smplx_params[frame_idx] = {}
        for key in ['root_pose', 'body_pose', 'lhand_pose', 'rhand_pose']:
            smplx_params[frame_idx][key] = nn.Parameter(axis_angle_to_rotation_6d(trainer.smplx_params[frame_idx][key].cuda()))
        for key in ['jaw_pose', 'leye_pose', 'reye_pose']:
            smplx_params[frame_idx][key] = nn.Parameter(axis_angle_to_rotation_6d(trainer.smplx_params[frame_idx][key].cuda()))
        smplx_params[frame_idx]['expr'] = nn.Parameter(trainer.smplx_params[frame_idx]['expr'] .cuda())
        smplx_params[frame_idx]['eyelid'] = nn.Parameter(trainer.smplx_params[frame_idx]['eyelid'].cuda())
        smplx_params[frame_idx]['trans'] = nn.Parameter(trainer.smplx_params[frame_idx]['trans'].cuda())

    # -fix_expr: one expression for the whole video, initialized from the first frame and
    # optimized by every frame, so blinks and head turns cannot leak into it (eyelid and the neck/head take
    # them). every frame holds the same tensor, so each batch optimizes the same parameter (frozen in the last
    # epoch, see opt_keys below)
    if args.fix_expr:
        expr_shared = nn.Parameter(trainer.smplx_params[min(trainer.smplx_params.keys())]['expr'].cuda())
        for frame_idx in smplx_params.keys():
            smplx_params[frame_idx]['expr'] = expr_shared

    # a face crop only observes the head, so freeze every body joint but the neck and the head.
    # without this the legs drift, as nothing in the loss constrains them. Adam has no weight decay
    # here (base.py), so a zeroed gradient means no update at all
    if args.face_only:
        body_pose_mask = torch.zeros((len(smflix.joint['part_idx']['body'])-1,1)).float().cuda()
        body_pose_mask[head_joint_idxs] = 1
        for frame_idx in smplx_params.keys():
            smplx_params[frame_idx]['body_pose'].register_hook(lambda grad: grad * body_pose_mask)

    # load optimized ID parameters (do not optimize them)
    with open(osp.join(id_root_path, 'shape_param.json')) as f:
        smplx_shape = torch.FloatTensor(json.load(f)).cuda().view(-1)
    with open(osp.join(id_root_path, 'face_offset.json')) as f:
        face_offset = torch.FloatTensor(json.load(f)).cuda().view(-1,3)[smflix.face_vertex_idx,:]
    with open(osp.join(id_root_path, 'joint_offset.json')) as f:
        joint_offset = torch.FloatTensor(json.load(f)).cuda().view(-1,3)
        
    with open(osp.join(id_root_path, 'betas_head.json')) as f:
        betas_head_init = torch.FloatTensor(json.load(f)).cuda().view(-1)
    for frame_idx in smplx_params.keys(): # never in opt_keys: a face crop cannot resolve 300 head shape dims,
        smplx_params[frame_idx]['betas_head'] = nn.Parameter(betas_head_init.clone()) # it just jitters ~2.4mm per frame

    # run_smflix.py saves trans as a 'vertices + trans' offset, but get_smplx_coord puts the root joint
    # at trans. the two differ by the pelvis offset, which the optimizer normally absorbs. trans is
    # pinned here, so add it explicitly or the head lands ~0.35m (490px at this focal) too low
    if args.face_only:
        smplx_input = {k: v[None] for k,v in smplx_params[min(smplx_params.keys())].items()}
        smplx_input.update({'shape': smplx_shape[None], 'face_offset': face_offset[None], \
                            'joint_offset': joint_offset[None], 'betas_head_init': betas_head_init[None]})
        with torch.no_grad(): # the root joint is the top of the kinematic tree, so no pose moves it
            _, _, root_cam = trainer.model.module.get_smplx_coord(trainer.model.module.process_input_smplx_param(smplx_input), cam_param=None)
        for frame_idx in smplx_params.keys():
            smplx_params[frame_idx]['trans'].data += root_cam[0]

    for epoch in range(cfg.end_epoch):
        for itr_data, data in enumerate(trainer.batch_generator):
            batch_size = data['kpt_img'].shape[0]

            pbar = tqdm(range(cfg.itr_opt_num), desc='epoch %d/%d itr_data %d/%d' % (epoch, cfg.end_epoch, itr_data, trainer.itr_per_epoch))
            for itr_opt in pbar:
                cfg.set_stage(itr_opt)

                # optimizer
                if itr_opt == 0:
                    optimizable_params = []
                    if args.face_only:
                        opt_keys = ['body_pose', 'jaw_pose', 'expr', 'eyelid'] # trans, betas_head and the eye pose are pinned
                    else:
                        opt_keys = ['root_pose', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'lhand_pose', 'rhand_pose', 'expr', 'trans']
                    if args.fix_expr and epoch == cfg.end_epoch-1: # frames are saved batch by batch in the last epoch, so freeze the shared expression there: every batch then saves the same value
                        opt_keys.remove('expr')
                    for frame_idx in data['frame_idx']:
                        for key in opt_keys:
                            optimizable_params.append(smplx_params[int(frame_idx)][key])
                    optimizable_params = list({id(p): p for p in optimizable_params}.values()) # --fix_expr shares one tensor
                    trainer.get_optimizer(optimizable_params)

                # inputs
                smplx_inputs = {'shape': [smplx_shape for _ in range(batch_size)], 'face_offset': [face_offset for _ in range(batch_size)], 'joint_offset': [joint_offset for _ in range(batch_size)], 'betas_head_init': [betas_head_init for _ in range(batch_size)]}
                for frame_idx in data['frame_idx']:
                    for key in ['root_pose', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'lhand_pose', 'rhand_pose', 'expr', 'eyelid', 'trans', 'betas_head']:
                        if key not in smplx_inputs:
                            smplx_inputs[key] = [smplx_params[int(frame_idx)][key]]
                        else:
                            smplx_inputs[key].append(smplx_params[int(frame_idx)][key])
                for key in smplx_inputs.keys():
                    smplx_inputs[key] = torch.stack(smplx_inputs[key])

                # forwrad
                trainer.set_lr(itr_opt)
                trainer.optimizer.zero_grad()
                loss, out = trainer.model(smplx_inputs, data, return_output=(itr_opt==cfg.itr_opt_num-1))
                loss = {k:loss[k].mean() for k in loss}
                
                # backward
                sum(loss[k] for k in loss).backward()
                trainer.optimizer.step()

                # log
                screen = ['lr: %g' % (trainer.get_lr())]
                screen += ['%s: %.4f' % ('loss_' + k, v.detach()) for k,v in loss.items()]
                pbar.set_postfix_str(' '.join(screen))
                if itr_opt == cfg.itr_opt_num-1:
                    trainer.logger.info('epoch %d/%d itr_data %d/%d ' % (epoch, cfg.end_epoch, itr_data, trainer.itr_per_epoch) + ' '.join(screen))
            
            # save
            if epoch != (cfg.end_epoch-1):
                continue

            save_root_path = osp.join(cfg.result_dir, 'smplx_optimized')
            os.makedirs(save_root_path, exist_ok=True)
            smplx_mesh_cam = out['smplx_mesh_cam'].detach().cpu()
            smplx_trans = out['smplx_trans'].detach().cpu().numpy()
            for i in range(batch_size):
                frame_idx = int(data['frame_idx'][i])

                # mesh
                save_path = osp.join(save_root_path, 'meshes')
                os.makedirs(save_path, exist_ok=True)
                save_ply(osp.join(save_path, str(frame_idx) + '.ply'), torch.FloatTensor(smplx_mesh_cam[i]).contiguous(), torch.IntTensor(smflix.face).contiguous())

                # smplx parameter
                save_path = osp.join(save_root_path, 'smplx_params')
                os.makedirs(save_path, exist_ok=True)
                with open(osp.join(save_path, str(frame_idx) + '.json'), 'w') as f:
                    json.dump({'root_pose': rotation_6d_to_axis_angle(smplx_params[frame_idx]['root_pose'].detach().cpu()).numpy().tolist(), \
                            'body_pose': rotation_6d_to_axis_angle(smplx_params[frame_idx]['body_pose'].detach().cpu()).numpy().tolist(), \
                            'jaw_pose': rotation_6d_to_axis_angle(smplx_params[frame_idx]['jaw_pose'].detach().cpu()).numpy().tolist(), \
                            'leye_pose': rotation_6d_to_axis_angle(smplx_params[frame_idx]['leye_pose'].detach().cpu()).numpy().tolist(), \
                            'reye_pose': rotation_6d_to_axis_angle(smplx_params[frame_idx]['reye_pose'].detach().cpu()).numpy().tolist(), \
                            'lhand_pose': rotation_6d_to_axis_angle(smplx_params[frame_idx]['lhand_pose'].detach().cpu()).numpy().tolist(), \
                            'rhand_pose': rotation_6d_to_axis_angle(smplx_params[frame_idx]['rhand_pose'].detach().cpu()).numpy().tolist(), \
                            'expr': smplx_params[frame_idx]['expr'].detach().cpu().numpy().tolist(), \
                            'eyelid': smplx_params[frame_idx]['eyelid'].detach().cpu().numpy().tolist(), \
                            'betas_head': smplx_params[frame_idx]['betas_head'].detach().cpu().numpy().tolist(), \
                            'trans': smplx_trans[i].tolist()}, f)


if __name__ == "__main__":
    main()
