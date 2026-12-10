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
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_rotation_6d, rotation_6d_to_matrix, matrix_to_axis_angle
from base import Trainer
from pytorch3d.io import save_ply
from utils.vis import render_mesh
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')
    parser.add_argument('--split', type=str, dest='split', default='captured')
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
    
    trainer = Trainer()
    trainer._make_batch_generator()
    trainer._make_model(id_opt=True)
    
    # register initial smplx parameters
    smplx_params = {}
    for frame_idx in trainer.smplx_params.keys():
        smplx_params[frame_idx] = {}
        for key in ['root_pose', 'body_pose', 'lhand_pose', 'rhand_pose', 'jaw_pose', 'leye_pose', 'reye_pose']:
            smplx_params[frame_idx][key] = nn.Parameter(axis_angle_to_rotation_6d(trainer.smplx_params[frame_idx][key].cuda()))
        smplx_params[frame_idx]['expr'] = nn.Parameter(trainer.smplx_params[frame_idx]['expr'].cuda())
        smplx_params[frame_idx]['eyelid'] = nn.Parameter(trainer.smplx_params[frame_idx]['eyelid'].cuda()) # not optimized, so it stays at the SMFLIX estimate
        smplx_params[frame_idx]['trans'] = nn.Parameter(trainer.smplx_params[frame_idx]['trans'].cuda())
    face_offset = torch.zeros((len(smflix.face_vertex_idx),3)).float().cuda() # ablation: not optimized
    joint_offset = nn.Parameter(torch.zeros((smflix.joint['num'],3)).float().cuda())

    # register initial identity parameters predicted by SMFLIX. betas_head_init is kept as a separate
    # constant because smflix_head_shape anchors betas_head to it, and nn.Parameter shares storage
    init_path = osp.join('..', 'data', 'subjects', cfg.subject_id, cfg.split, 'smflix_init')
    with open(osp.join(init_path, 'shape.json')) as f:
        smplx_shape = nn.Parameter(torch.FloatTensor(json.load(f))[:smflix.shape_param_dim].cuda())
    with open(osp.join(init_path, 'betas_head.json')) as f:
        betas_head_init = torch.FloatTensor(json.load(f)).cuda()
    betas_head = nn.Parameter(betas_head_init.clone())

    for epoch in range(cfg.end_epoch):
        for itr_data, data in enumerate(trainer.batch_generator):
            batch_size = data['kpt_img'].shape[0]

            # a progress bar instead of one log line per step
            pbar = tqdm(range(cfg.itr_opt_num),
                        desc='epoch %d/%d data %d/%d' % (epoch+1, cfg.end_epoch, itr_data+1, trainer.itr_per_epoch))
            for itr_opt in pbar:
                cfg.set_stage(itr_opt)

                # optimizer
                if itr_opt == 0:
                    if epoch == (cfg.end_epoch - 1):
                        optimizable_params = [] # do not optimize shared parameters to make per-frame parameters consistent with the shared ones
                    else:
                        optimizable_params = [smplx_shape, joint_offset, betas_head] # all shared parameters
                    for frame_idx in data['frame_idx']:
                        for key in ['root_pose', 'body_pose', 'lhand_pose', 'rhand_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'expr', 'trans']:
                            optimizable_params.append(smplx_params[int(frame_idx)][key])
                    trainer.get_optimizer(optimizable_params) # Adam?

                # inputs
                smplx_inputs = {'shape': [smplx_shape for _ in range(batch_size)], 'face_offset': [face_offset for _ in range(batch_size)], 'joint_offset': [joint_offset for _ in range(batch_size)], 'betas_head': [betas_head for _ in range(batch_size)], 'betas_head_init': [betas_head_init for _ in range(batch_size)]}
                for frame_idx in data['frame_idx']:
                    for key in ['root_pose', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'lhand_pose', 'rhand_pose', 'expr', 'eyelid', 'trans']:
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
                # dropped a leftover `print(cfg.result_dir)` that
                # fired on every optimization step

                # live totals on the bar; the full breakdown is
                # logged once per epoch below instead of 250x per epoch
                pbar.set_postfix(loss='%.4f' % float(sum(loss.values())),
                                 lr='%g' % trainer.get_lr())

            # moved out of the loop -- one summary line (console +
            # output/log/) carrying the final loss breakdown for this epoch
            pbar.close()
            screen = [
                'epoch %d/%d itr_data %d/%d done:' % (epoch+1, cfg.end_epoch, itr_data+1, trainer.itr_per_epoch),
                'lr: %g' % (trainer.get_lr()),
                ]
            screen += ['%s: %.4f' % ('loss_' + k, v.detach()) for k,v in loss.items()]
            trainer.logger.info(' '.join(screen))

            # per-epoch check: the fitted mesh rendered on the image (render | overlay, like vis.py) with
            # the sapiens keypoints (green) and the projected SMFLIX keypoints (red), same dot size. body and feet only
            vis_path = osp.join(cfg.result_dir, 'smplx_optimized', 'fit_vis')
            os.makedirs(vis_path, exist_ok=True)
            dataset = trainer.trainset_loader
            kpt_idx = [k for k, name in enumerate(smflix.kpt['name']) if not name.startswith('Face_') and \
                       k not in smflix.kpt['part_idx']['lhand'] and k not in smflix.kpt['part_idx']['rhand']]
            for i in range(batch_size):
                frame_idx = int(data['frame_idx'][i])
                img = cv2.imread(osp.join(dataset.root_path, 'images', str(frame_idx) + '.png'))
                cam = dataset.cam_params[frame_idx]
                render = render_mesh(out['smplx_mesh_cam'][i].detach().cpu().numpy(), smflix.face, {'focal': cam['focal'], 'princpt': cam['princpt']}, img, 1.0).astype(np.uint8)
                overlay = cv2.addWeighted(render, 0.7, img, 0.3, 0)
                kpt_cam = out['smplx_kpt_cam'][i].detach().cpu().numpy()
                kpt_proj = np.stack((kpt_cam[:,0] / kpt_cam[:,2] * cam['focal'][0] + cam['princpt'][0], kpt_cam[:,1] / kpt_cam[:,2] * cam['focal'][1] + cam['princpt'][1]), 1)
                kpt_gt = dataset.kpts[frame_idx]
                radius = max(2, img.shape[0] // 250)
                for panel in (render, overlay):
                    for k in kpt_idx:
                        if kpt_gt[k,2] > 0.3: # the fit's own validity threshold (dataset.py)
                            cv2.circle(panel, (int(round(kpt_gt[k,0])), int(round(kpt_gt[k,1]))), radius, (0,255,0), -1)
                        cv2.circle(panel, (int(round(kpt_proj[k,0])), int(round(kpt_proj[k,1]))), radius, (0,0,255), -1)
                cv2.putText(render, 'epoch %d  gt: green  smflix: red' % (epoch+1), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                cv2.imwrite(osp.join(vis_path, 'epoch%d_%d.jpg' % (epoch+1, frame_idx)), np.concatenate((render, overlay), 1))

            # save
            if epoch != (cfg.end_epoch-1):
                continue

            save_root_path = osp.join(cfg.result_dir, 'smplx_optimized')
            os.makedirs(save_root_path, exist_ok=True)
            smplx_mesh_cam = out['smplx_mesh_cam'].detach().cpu()
            smplx_mesh_cam_wo_fo = out['smplx_mesh_cam_wo_fo'].detach().cpu()
            smplx_trans = out['smplx_trans'].detach().cpu().numpy()
            smplx_mesh_wo_pose_wo_expr = out['smplx_mesh_wo_pose_wo_expr'].detach().cpu()
            smplx_mesh_wo_pose_wo_expr_wo_fo = out['smplx_mesh_wo_pose_wo_expr_wo_fo'].detach().cpu()
            for i in range(batch_size):
                frame_idx = int(data['frame_idx'][i])

                # mesh
                if (itr_data == 0) and (i == 0):
                    save_ply(osp.join(save_root_path, 'smplx_wo_pose_wo_expr.ply'), torch.FloatTensor(smplx_mesh_wo_pose_wo_expr[i]).contiguous(), torch.IntTensor(smflix.face).contiguous())
                    save_ply(osp.join(save_root_path, 'smplx_wo_pose_wo_expr_wo_fo.ply'), torch.FloatTensor(smplx_mesh_wo_pose_wo_expr_wo_fo[i]).contiguous(), torch.IntTensor(smflix.face).contiguous())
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
                            'trans': smplx_trans[i].tolist()}, f)
                if (itr_data == 0) and (i == 0):
                    # shape parameter
                    with open(osp.join(save_root_path, 'shape_param.json'), 'w') as f:
                        json.dump(smplx_shape.detach().cpu().numpy().tolist(), f)
                    # face offset
                    _face_offset = smflix.get_face_offset(face_offset[None,:,:])[0]
                    with open(osp.join(save_root_path, 'face_offset.json'), 'w') as f:
                        json.dump(_face_offset.detach().cpu().numpy().tolist(), f)
                    # joint offset
                    _joint_offset = smflix.get_joint_offset(joint_offset[None,:,:])[0]
                    with open(osp.join(save_root_path, 'joint_offset.json'), 'w') as f:
                        json.dump(_joint_offset.detach().cpu().numpy().tolist(), f)
                    # head shape
                    with open(osp.join(save_root_path, 'betas_head.json'), 'w') as f:
                        json.dump(betas_head.detach().cpu().numpy().tolist(), f)

if __name__ == "__main__":
    main()
