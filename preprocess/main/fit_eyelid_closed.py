"""Decide the SMFLIX eyelid parameter for the generated closed-eye anchor.

Why not a landmark or photometric fit. The anchor image is a FULLY closed eye, so neither can pin the
value down: once the lids touch, the eye is shut in the image no matter how much further the blendshape
pushes, and the avatar's own eye colour is the thing this whole stage is meant to repair, so matching
rgb would be circular. What IS well defined is the contact point. The SMFLIX eyelid basis is linear and
unbounded, so past contact the upper lid simply slides through the lower one; the smallest value that
closes the eye is therefore the only non-degenerate choice.

So: pin every parameter to the captured fit, sweep the eyelid per eye, rasterize the head mesh, and take
the smallest value at which that eyeball stops being the front-most surface anywhere.

    captured/face_patches_closed/eyelid_closed.json   the value, the per-eye closure points and the curve
    captured/face_patches_closed/eyelid_closed.png    the lid band drawn over the generated closed image

Run from preprocess/main:
    python fit_eyelid_closed.py --subject_id $SUBJECT_ID [--margin 0.10]
"""
import argparse
import json
import os
import os.path as osp

import numpy as np
import cv2
import torch
from config import cfg
from utils.smflix import smflix
from nets.layer import rasterize_xy, render_vertex_texture


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')
    parser.add_argument('--root_path', type=str, dest='root_path', default=None)  # skips the data/subjects symlink
    parser.add_argument('--margin', type=float, dest='margin', default=0.10)  # added to the contact value
    parser.add_argument('--grid_max', type=float, dest='grid_max', default=2.0)
    parser.add_argument('--grid_step', type=float, dest='grid_step', default=0.05)
    args = parser.parse_args()
    assert args.subject_id, "Please set subjects ID"
    return args


# ---- helpers ----
def load_identity(id_path):
    missing = [n for n in ('shape_param.json', 'face_offset.json', 'joint_offset.json', 'betas_head.json')
               if not osp.isfile(osp.join(id_path, n))]
    assert not missing, ('%s missing from %s. betas_head.json only exists for subjects fitted with the SMFLIX '
                        'preprocess; re-run run_captured.py for this subject.' % (', '.join(missing), id_path))
    get = lambda name: torch.FloatTensor(json.load(open(osp.join(id_path, name)))).cuda()
    return (get('shape_param.json').view(-1),
            get('face_offset.json').view(-1, 3)[smflix.face_vertex_idx, :],
            get('joint_offset.json').view(-1, 3),
            get('betas_head.json').view(-1))


def face_patch_camera(cam_path, bbox_path, patch_hw):
    cam = json.load(open(cam_path))
    bx, by, bw, bh = json.load(open(bbox_path))
    focal = [cam['focal'][0] / bw * patch_hw[1], cam['focal'][1] / bh * patch_hw[0]]
    princpt = [(cam['princpt'][0] - bx) / bw * patch_hw[1], (cam['princpt'][1] - by) / bh * patch_hw[0]]
    return {'focal': torch.FloatTensor(focal).cuda().view(1, 2),
            'princpt': torch.FloatTensor(princpt).cuda().view(1, 2)}


def posed_vertices(layer, param, identity, eyelid):
    """param: the captured fit. eyelid: (N,2). -> (N, V, 3) in camera space."""
    shape, face_offset, joint_offset, betas_head = identity
    n = eyelid.shape[0]
    rep = lambda k, d: torch.FloatTensor(param[k]).cuda().view(1, -1).repeat(n, 1) if k in param else torch.zeros((n, d)).cuda()
    out = layer(global_orient=rep('root_pose', 3), body_pose=rep('body_pose', (len(smflix.joint['part_idx']['body']) - 1) * 3),
                jaw_pose=rep('jaw_pose', 3), leye_pose=rep('leye_pose', 3), reye_pose=rep('reye_pose', 3),
                left_hand_pose=rep('lhand_pose', len(smflix.joint['part_idx']['lhand']) * 3),
                right_hand_pose=rep('rhand_pose', len(smflix.joint['part_idx']['rhand']) * 3),
                expression=rep('expr', smflix.expr_param_dim), eyelid=eyelid,
                betas=shape[None].repeat(n, 1), betas_head=betas_head[None].repeat(n, 1),
                face_offset=smflix.get_face_offset(face_offset[None].repeat(n, 1, 1)),
                joint_offset=smflix.get_joint_offset(joint_offset[None].repeat(n, 1, 1)))
    return out.vertices + torch.FloatTensor(param['trans']).cuda().view(1, 1, 3)


def eye_masks():
    am = smflix.layer.lbs_weights.argmax(1)
    return [(am == smflix.joint['name'].index(n)).float().cuda() for n in ('L_Eye', 'R_Eye')]


# ---- main ----
def main():
    args = parse_args()
    cfg.set_args(args.subject_id, split='captured')
    import copy
    layer = copy.deepcopy(smflix.layer).cuda()

    root = osp.join(args.root_path if args.root_path else osp.join('..', 'data', 'subjects', args.subject_id), 'captured')
    patch_dir = osp.join(root, 'face_patches_closed')
    closed_path = osp.join(patch_dir, 'images', '0.png')
    assert osp.isfile(closed_path), 'run preprocess/tools/run_liveportrait_eye.py first (%s)' % closed_path
    closed_img = cv2.imread(closed_path)
    patch_hw = closed_img.shape[:2]

    identity = load_identity(osp.join(root, 'smplx_optimized'))
    param = json.load(open(osp.join(root, 'smplx_optimized', 'smplx_params', '0.json')))
    cam = face_patch_camera(osp.join(root, 'cam_params', '0.json'), osp.join(root, 'face_patches', 'bbox', '0.json'), patch_hw)
    captured_eyelid = np.array(param.get('eyelid', [0., 0.]), dtype=np.float32)
    print('captured fitted eyelid %s | face patch %dx%d' % (captured_eyelid.round(3), patch_hw[1], patch_hw[0]))

    # sweep each lid on its own, with the other held at the captured value
    grid = np.arange(0.0, args.grid_max + 1e-6, args.grid_step, dtype=np.float32)
    is_eye = eye_masks()
    curves, contact = [], []
    with torch.no_grad():
        for side in (0, 1):
            eyelid = np.tile(captured_eyelid[None], (len(grid), 1))
            eyelid[:, side] = grid
            verts = posed_vertices(layer, param, identity, torch.from_numpy(eyelid).cuda())
            area = []
            for i in range(len(grid)):
                frag = rasterize_xy(verts[i:i + 1], smflix.face, cam, patch_hw)
                area.append(int((render_vertex_texture(frag, is_eye[side][None], smflix.face)[0] > 0.9).sum()))
            area = np.array(area)
            shut = np.flatnonzero(area == 0)
            assert len(shut), '%s lid never closes the eye up to %.2f' % ('LR'[side], args.grid_max)
            curves.append(area.tolist())
            contact.append(float(grid[shut[0]]))
            print('  %s lid: visible eyeball %d px at 0.0 -> 0 px from eyelid %.2f' % ('LR'[side], area[0], contact[-1]))

    eyelid = [round(c + args.margin, 4) for c in contact]
    print('closed-anchor eyelid %s  (contact %s + margin %.2f)' % (eyelid, [round(c, 2) for c in contact], args.margin))

    with open(osp.join(patch_dir, 'eyelid_closed.json'), 'w') as f:
        json.dump({'eyelid': eyelid, 'contact': contact, 'margin': args.margin,
                   'captured_eyelid': captured_eyelid.tolist(),
                   'grid': grid.tolist(), 'visible_eyeball_px': {'left': curves[0], 'right': curves[1]}}, f, indent=1)
    print('wrote ' + osp.join(patch_dir, 'eyelid_closed.json'))

    # draw the lid band where the chosen value puts it, next to where the captured (open) value puts it.
    # green should sit on the closed lid in the generated image; red shows where it started
    lid_band = torch.nonzero(smflix.layer.eyeliddirs.float().cuda().norm(dim=1).sum(1) > 1e-4).view(-1)
    with torch.no_grad():
        verts = posed_vertices(layer, param, identity,
                               torch.FloatTensor([eyelid, captured_eyelid.tolist()]).cuda())[:, lid_band, :]
    uv = torch.stack((cam['focal'][0, 0] * verts[:, :, 0] / verts[:, :, 2] + cam['princpt'][0, 0],
                      cam['focal'][0, 1] * verts[:, :, 1] / verts[:, :, 2] + cam['princpt'][0, 1]), 2).cpu().numpy()
    tiles = [closed_img]
    for i, colour in enumerate(((0, 255, 0), (0, 0, 255))):
        t = closed_img.copy()
        for x, y in uv[i].round().astype(int):
            if 0 <= x < patch_hw[1] and 0 <= y < patch_hw[0]:
                t[y, x] = colour
        tiles.append(t)
    cv2.imwrite(osp.join(patch_dir, 'eyelid_closed.png'), np.concatenate(tiles, 1))
    print('wrote ' + osp.join(patch_dir, 'eyelid_closed.png') + '  (closed image | lid band at the chosen eyelid | at the captured eyelid)')


if __name__ == '__main__':
    main()
