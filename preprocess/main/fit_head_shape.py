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

# estimate ONE head shape (betas_head) from a LivePortrait video that animates the captured
# face crop through many head angles. everything but the head is pinned to the captured fit, and betas_head

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')
    parser.add_argument('--split', type=str, dest='split', default=osp.join('captured', 'head_shape'))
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
    cfg.end_epoch = 2

    trainer = Trainer()
    trainer._make_batch_generator()
    trainer._make_model(id_opt=False)

    root_path = osp.join('..', 'data', 'subjects', cfg.subject_id, cfg.split)
    id_root_path = osp.join('..', 'data', 'subjects', cfg.subject_id, osp.dirname(cfg.split), 'smplx_optimized') # split is '<captured split>/head_shape'

    # [1] register initial smplx parameters
    head_joint_idxs = [smflix.joint['name'].index(x)-1 for x in ('Neck', 'Head')]
    with open(osp.join(id_root_path, 'smplx_params', '0.json')) as f: 
        captured_param = {k: torch.FloatTensor(v) for k,v in json.load(f).items()}
    for frame_idx in trainer.smplx_params.keys():
        init_param = trainer.smplx_params[frame_idx]
        head_pose = init_param['body_pose'][head_joint_idxs].clone() # the neck and the head keep their per-frame estimate
        for key in ['root_pose', 'lhand_pose', 'rhand_pose']:
            init_param[key] = captured_param[key].clone()
        init_param['body_pose'] = captured_param['body_pose'].clone()
        init_param['body_pose'][head_joint_idxs] = head_pose
        init_param['trans'] = captured_param['trans'].clone() # set_crop_camera.py makes this split's camera the captured one

    smplx_params = {}
    for frame_idx in trainer.smplx_params.keys():
        smplx_params[frame_idx] = {}
        for key in ['root_pose', 'body_pose', 'lhand_pose', 'rhand_pose', 'jaw_pose', 'leye_pose', 'reye_pose']:
            smplx_params[frame_idx][key] = nn.Parameter(axis_angle_to_rotation_6d(trainer.smplx_params[frame_idx][key].cuda()))
        smplx_params[frame_idx]['expr'] = nn.Parameter(trainer.smplx_params[frame_idx]['expr'].cuda())
        smplx_params[frame_idx]['eyelid'] = nn.Parameter(trainer.smplx_params[frame_idx]['eyelid'].cuda())
        smplx_params[frame_idx]['trans'] = nn.Parameter(trainer.smplx_params[frame_idx]['trans'].cuda())

    # [2] only the head is observed, so freeze every body joint but the neck and the head. 
    body_pose_mask = torch.zeros((len(smflix.joint['part_idx']['body'])-1,1)).float().cuda()
    body_pose_mask[head_joint_idxs] = 1
    for frame_idx in smplx_params.keys():
        smplx_params[frame_idx]['body_pose'].register_hook(lambda grad: grad * body_pose_mask)

    # [3] load optimized ID parameters (do not optimize them)
    with open(osp.join(id_root_path, 'shape_param.json')) as f:
        smplx_shape = torch.FloatTensor(json.load(f)).cuda().view(-1)
    with open(osp.join(id_root_path, 'face_offset.json')) as f:
        face_offset = torch.FloatTensor(json.load(f)).cuda().view(-1,3)[smflix.face_vertex_idx,:]
    with open(osp.join(id_root_path, 'joint_offset.json')) as f:
        joint_offset = torch.FloatTensor(json.load(f)).cuda().view(-1,3)

    # [4] head shape (optimized param)
    with open(osp.join(id_root_path, 'betas_head.json')) as f:
        betas_head_init = torch.FloatTensor(json.load(f)).cuda().view(-1)
    betas_head = nn.Parameter(betas_head_init.clone())

    # [5] run_smflix.py saves trans as a 'vertices + trans' offset, but get_smplx_coord puts the root joint
    # at trans. the two differ by the pelvis offset, which the optimizer normally absorbs. trans is
    # pinned here, so add it explicitly or the head lands ~0.35m too low
    id_inputs = {'shape': smplx_shape[None], 'face_offset': face_offset[None], \
                 'joint_offset': joint_offset[None], 'betas_head': betas_head_init[None], 'betas_head_init': betas_head_init[None]}
    probe = {k: v[None] for k,v in smplx_params[min(smplx_params.keys())].items()}
    probe.update(id_inputs)
    with torch.no_grad(): # the root joint is the top of the kinematic tree, so no pose moves it
        _, _, root_cam = trainer.model.module.get_smplx_coord(trainer.model.module.process_input_smplx_param(probe), cam_param=None)
    for frame_idx in smplx_params.keys():
        smplx_params[frame_idx]['trans'].data += root_cam[0]

    for epoch in range(cfg.end_epoch):
        for itr_data, data in enumerate(trainer.batch_generator):
            batch_size = data['kpt_img'].shape[0]

            pbar = tqdm(range(cfg.itr_opt_num), desc='epoch %d/%d itr_data %d/%d' % (epoch, cfg.end_epoch, itr_data, trainer.itr_per_epoch))
            for itr_opt in pbar:
                cfg.set_stage(itr_opt)

                # [6] optimizer
                if itr_opt == 0:
                    optimizable_params = [betas_head] # shared, so it goes in once rather than per frame
                    for frame_idx in data['frame_idx']:
                        for key in ['body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'expr', 'eyelid']: # trans is pinned to the captured fit
                            optimizable_params.append(smplx_params[int(frame_idx)][key])
                    trainer.get_optimizer(optimizable_params)

                # [7] inputs. stacking the same betas_head batch_size times keeps one leaf, so every frame's
                # gradient sums into it and one step moves the shape that suits all of them at once
                smplx_inputs = {'shape': [smplx_shape for _ in range(batch_size)], 'face_offset': [face_offset for _ in range(batch_size)], \
                                'joint_offset': [joint_offset for _ in range(batch_size)], 'betas_head': [betas_head for _ in range(batch_size)], \
                                'betas_head_init': [betas_head_init for _ in range(batch_size)]}
                for frame_idx in data['frame_idx']:
                    for key in ['root_pose', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'lhand_pose', 'rhand_pose', 'expr', 'eyelid', 'trans']:
                        if key not in smplx_inputs:
                            smplx_inputs[key] = [smplx_params[int(frame_idx)][key]]
                        else:
                            smplx_inputs[key].append(smplx_params[int(frame_idx)][key])
                for key in smplx_inputs.keys():
                    smplx_inputs[key] = torch.stack(smplx_inputs[key])

                # [8] forward
                trainer.set_lr(itr_opt)
                trainer.optimizer.zero_grad()
                loss, out = trainer.model(smplx_inputs, data, return_output=(itr_opt==cfg.itr_opt_num-1))
                loss = {k:loss[k].mean() for k in loss}

                # [9] backward
                sum(loss[k] for k in loss).backward()
                trainer.optimizer.step()

                screen = ['lr: %g' % (trainer.get_lr())]
                screen += ['%s: %.4f' % ('loss_' + k, v.detach()) for k,v in loss.items()]
                pbar.set_postfix_str(' '.join(screen))
                if itr_opt == cfg.itr_opt_num-1:
                    trainer.logger.info('epoch %d/%d itr_data %d/%d ' % (epoch, cfg.end_epoch, itr_data, trainer.itr_per_epoch) + ' '.join(screen))

            if epoch != (cfg.end_epoch-1):
                continue

            # save
            save_root_path = osp.join(cfg.result_dir, 'smplx_optimized')
            os.makedirs(osp.join(save_root_path, 'meshes'), exist_ok=True)
            os.makedirs(osp.join(save_root_path, 'renders'), exist_ok=True)

            with open(osp.join(save_root_path, 'betas_head.json'), 'w') as f:
                json.dump(betas_head.detach().cpu().numpy().tolist(), f)

            smplx_mesh_cam = out['smplx_mesh_cam'].detach().cpu()
            panels = {}
            for i in range(batch_size):
                frame_idx = int(data['frame_idx'][i])
                save_ply(osp.join(save_root_path, 'meshes', str(frame_idx) + '.ply'), \
                        torch.FloatTensor(smplx_mesh_cam[i]).contiguous(), torch.IntTensor(smflix.face).contiguous())

                img = cv2.imread(osp.join(root_path, 'images', str(frame_idx) + '.png'))
                with open(osp.join(root_path, 'cam_params', str(frame_idx) + '.json')) as f:
                    cam_param = {k: np.array(v, dtype=np.float32) for k,v in json.load(f).items()}
                render = render_mesh(smplx_mesh_cam[i].numpy(), smflix.face, \
                        {'focal': cam_param['focal'], 'princpt': cam_param['princpt']}, img, 1.0).astype(np.uint8)

                overlay = cv2.addWeighted(render, 0.7, img, 0.3, 0)
                cv2.imwrite(osp.join(save_root_path, 'renders', str(frame_idx) + '.jpg'), overlay)
                panels[frame_idx] = overlay

            col_num = 8
            idxs = sorted(panels.keys())
            size = max(panels[idxs[0]].shape[:2])
            tile = lambda idx: cv2.putText(cv2.resize(panels[idx], (256, 256)), str(idx), (8, 26), cv2.FONT_HERSHEY_PLAIN, 1.6, (0,0,255), 2)
            rows = [np.concatenate([tile(idx) for idx in idxs[r:r+col_num]], 1) for r in range(0, len(idxs), col_num)]
            rows = [r for r in rows if r.shape[1] == 256*col_num]
            if rows:
                cv2.imwrite(osp.join(save_root_path, 'head_shape_check.jpg'), np.concatenate(rows, 0))

            # vis.py / unwrap.py
            captured = {k: axis_angle_to_rotation_6d(captured_param[k].cuda())[None] \
                        for k in ['root_pose', 'body_pose', 'lhand_pose', 'rhand_pose', 'jaw_pose', 'leye_pose', 'reye_pose']}
            captured['expr'] = captured_param['expr'].cuda()[None]
            captured['eyelid'] = captured_param.get('eyelid', torch.zeros(2)).cuda()[None] # zero is the neutral value fits made before eyelid existed implicitly used
            captured['trans'] = captured_param['trans'].cuda()[None] + root_cam # saved trans is 'vertices + trans'
            captured.update(id_inputs)
            captured['betas_head'] = betas_head.detach()[None]
            with torch.no_grad():
                mesh_cam, _, _ = trainer.model.module.get_smplx_coord(trainer.model.module.process_input_smplx_param(captured), cam_param=None)
            save_ply(osp.join(save_root_path, 'captured_mesh.ply'), mesh_cam[0].cpu().contiguous(), torch.IntTensor(smflix.face).contiguous())

if __name__ == "__main__":
    main()