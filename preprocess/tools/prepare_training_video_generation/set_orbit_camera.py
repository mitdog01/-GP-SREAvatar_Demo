"""Cameras and per-frame SMFLIX params for the HyPlaneHead orbit frames staged in <split>/hyplane.

    python set_orbit_camera.py --root_path <split>/hyplane [--captured_path ...]

The orbit is the captured head rendered by a camera circling the EG3D canonical head, so no pose is estimated. One
similarity (s, R, t) between the EG3D world and the captured camera frame is solved for the whole orbit; every view's
EG3D camera is then a rigid transform of the captured fit. The similarity starts from the SMFLIX head rotation and
Head joint (utils/hyplane.py) and is refined, rigid only, against the Sapiens keypoints of the staged frames: the
inner face landmarks on the yaw-0 frame, the ears in the side views (weight w_ear; switched off when Sapiens is not
confident about them, e.g. a hat) and the face-side profile silhouette of the RVM mask around yaw 90 / 270 (w_sil).
Identity, body pose and expression stay the captured fit's, so nothing but root_pose / trans differs per frame.

Reads hyplane_cameras.json, keypoints_whole_body/{k}.json (run_sapiens_kpt.py), masks/{k}.png (run_rvm.py) and
../../captured/smplx_optimized. Writes, for every frame k:
  cam_params/{k}.json                     R = I, t = 0 and the EG3D render's focal / princpt: like the LivePortrait
                                          splits the camera is the frame, so the rest of the pipeline needs no R / t
  smplx_optimized/smplx_params/{k}.json   captured 0.json with root_pose / trans rigidly moved into view k
  smplx_optimized/meshes/{k}.ply          that mesh in camera coordinates (vis.py, unwrap.py)
  orbit_calibration.json                  the similarity and the fit errors, for the record
Yaw convention of hyplane_cameras.json: 0 = front, 90 = the head's right profile (nose to image right).
"""
import os
import os.path as osp
import sys
import json
import pickle
import argparse
import inspect
import numpy as np
import cv2
import torch
from pytorch3d.transforms import axis_angle_to_matrix

cur_dir = osp.dirname(osp.abspath(__file__))
root_dir = osp.join(cur_dir, '..', '..')
sys.path.insert(0, osp.join(root_dir, 'main'))
sys.path.insert(0, osp.join(root_dir, 'common'))
from config import cfg  # noqa: E402
from utils.smflix import smflix  # noqa: E402
from utils.hyplane import similarity_init, view_transform, rigid_params, pixel_intrinsics  # noqa: E402

SAPIENS_PAIRS = [(0, 'Nose'), (1, 'L_Eye'), (2, 'R_Eye'), (3, 'L_Ear'), (4, 'R_Ear')] + \
                [(40 + k, 'Face_%d' % (k + 1)) for k in range(51)]  # COCO-wholebody index -> SMFLIX kpt name (inner 51 = iBUG 18-68)
FACE_REGIONS = ('face', 'forehead', 'nose', 'lips', 'eye_region')  # FLAME_masks regions of the profile silhouette


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')  # <split>/hyplane
    parser.add_argument('--captured_path', type=str, dest='captured_path')  # default <split>/../captured
    parser.add_argument('--itr', type=int, default=300)
    parser.add_argument('--score_thr', type=float, default=0.5)  # Sapiens keypoint score to count as observed
    parser.add_argument('--w_ear', type=float, default=1.0)  # ear term vs the face term (each a mean over its own observations)
    parser.add_argument('--w_sil', type=float, default=1.0)  # profile-silhouette term; 0 disables it
    parser.add_argument('--ear_off_thr', type=float, default=0.7)  # mean visible-ear score below this: no ear term (bare ears score ~0.87, a beanie 0.56)
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args


args = parse_args()
root_path = args.root_path
cap_path = args.captured_path if args.captured_path else osp.join(root_path, '..', '..', 'captured')
dev = 'cuda'

# ---- captured fit (everything fixed) ----
with open(osp.join(cap_path, 'smplx_optimized', 'smplx_params', '0.json')) as f:
    params0 = json.load(f)
prm = {k: torch.FloatTensor(v).to(dev).view(1, -1) for k, v in params0.items()}
ident = {k: torch.FloatTensor(json.load(open(osp.join(cap_path, 'smplx_optimized', k + '.json')))).to(dev)
         for k in ('shape_param', 'face_offset', 'joint_offset', 'betas_head')}
layer = smflix.layer.to(dev)


def forward(root_pose=None, trans=None, zero_pose=False):
    kw = dict(global_orient=prm['root_pose'] if root_pose is None else root_pose,
              body_pose=torch.zeros_like(prm['body_pose']) if zero_pose else prm['body_pose'],
              jaw_pose=prm['jaw_pose'], leye_pose=prm['leye_pose'], reye_pose=prm['reye_pose'],
              left_hand_pose=prm['lhand_pose'], right_hand_pose=prm['rhand_pose'], expression=prm['expr'],
              betas=ident['shape_param'].view(1, -1), betas_head=ident['betas_head'].view(1, -1),
              face_offset=ident['face_offset'].view(1, -1, 3), joint_offset=ident['joint_offset'].view(1, -1, 3),
              transl=prm['trans'] if trans is None else trans)
    if 'eyelid' in prm and 'eyelid' in inspect.signature(layer.forward).parameters:
        kw['eyelid'] = prm['eyelid']
    with torch.no_grad():
        return layer(**kw)


out = forward()
verts, joints = out.vertices[0], out.joints[0]
j0 = forward(root_pose=torch.zeros(1, 3, device=dev), trans=torch.zeros(1, 3, device=dev), zero_pose=True).joints[0, 0].cpu().numpy().astype(np.float64)  # rest pelvis
kname, kidx = list(smflix.kpt['name']), list(smflix.kpt['idx'])
pts = torch.stack([joints[kidx[kname.index(n)]] for _, n in SAPIENS_PAIRS])  # [N,3]
sap_idx = torch.LongTensor([i for i, _ in SAPIENS_PAIRS]).to(dev)
is_face = torch.BoolTensor([n.startswith('Face') for _, n in SAPIENS_PAIRS]).to(dev)
is_lear = torch.BoolTensor([n == 'L_Ear' for _, n in SAPIENS_PAIRS]).to(dev)
is_rear = torch.BoolTensor([n == 'R_Ear' for _, n in SAPIENS_PAIRS]).to(dev)
is_ear = is_lear | is_rear
jaw_pts = torch.stack([joints[kidx[kname.index('Face_%d' % k)]] for k in range(52, 69)])  # contour, for the silhouette row band
nose_pt, head_pt = joints[kidx[kname.index('Nose')]], joints[smflix.joint['name'].index('Head')]
masks = pickle.load(open(osp.join(cfg.human_model_path, 'flame', 'FLAME_masks.pkl'), 'rb'), encoding='latin1')
flame_ids = np.unique(np.concatenate([np.asarray(masks[r]).reshape(-1) for r in FACE_REGIONS if r in masks]))
face_verts = verts[torch.LongTensor(np.asarray(smflix.face_vertex_idx)[flame_ids]).to(dev)]

# ---- staged frames: EG3D cameras, Sapiens keypoints, masks ----
with open(osp.join(root_path, 'hyplane_cameras.json')) as f:
    cams = json.load(f)
frames = sorted(cams, key=int)
res = cv2.imread(osp.join(root_path, 'images', frames[0] + '.png')).shape[0]
yaw = torch.FloatTensor([cams[k]['yaw_deg'] for k in frames]).to(dev)
w2c = [np.linalg.inv(np.array(cams[k]['cam2world'], dtype=np.float64).reshape(4, 4))[:3] for k in frames]
Re = torch.FloatTensor(np.stack([m[:, :3] for m in w2c])).to(dev)
te = torch.FloatTensor(np.stack([m[:, 3] for m in w2c])).to(dev)
Kv = torch.FloatTensor(np.stack([np.array(cams[k]['intrinsics']).reshape(3, 3) * np.array([[res], [res], [1]]) for k in frames])).to(dev)
sap = torch.FloatTensor(np.stack([np.array(json.load(open(osp.join(root_path, 'keypoints_whole_body', k + '.json'))), dtype=np.float32) for k in frames])).to(dev)
obs, score = sap[:, sap_idx, :2], sap[:, sap_idx, 2]

# visibility by yaw: Sapiens keeps scoring face points on the back of the head and the occluded far ear, so the
# score alone is not a visibility test. at yaw 90 the head's right profile faces the camera
face_vis = ((yaw <= 60) | (yaw >= 300))
rear_vis = ((yaw <= 195) | (yaw >= 345))
lear_vis = ((yaw >= 165) | (yaw <= 15))
side = (((yaw - 90).abs() <= 30) | ((yaw - 270).abs() <= 30))
vis = torch.ones_like(score)
vis[:, ~is_ear] *= face_vis[:, None].float()
vis[:, is_lear] *= lear_vis[:, None].float()
vis[:, is_rear] *= rear_vis[:, None].float()
conf = (score > args.score_thr).float() * vis
ear_score = float((score * vis)[:, is_ear][side].sum() / vis[:, is_ear][side].sum().clamp(min=1))
w_ear = args.w_ear if ear_score >= args.ear_off_thr else 0.0
print('[orbit cam] visible-ear score in the side views %.2f -> ear weight %g' % (ear_score, w_ear))
# the face is observed in one frame (yaw 0), the ears in ~60, so each term is a mean over its own observations and
# w_ear / w_sil weigh the terms, not the points
w_face, w_ears = conf * (~is_ear)[None].float(), conf * is_ear[None].float()

# ---- similarity: analytic start + rigid refinement ----
s0, R0, t0 = similarity_init(params0, head_pt.cpu().numpy())
R0_t, t0_t = torch.FloatTensor(R0).to(dev), torch.FloatTensor(t0).to(dev)
dR_aa = torch.zeros(3, device=dev, requires_grad=True)
ds = torch.zeros(1, device=dev, requires_grad=True)
dt = torch.zeros(3, device=dev, requires_grad=True)


def project(X):
    """X [N,3] captured frame -> [V,N,2] px through the current similarity and the EG3D cameras."""
    R = axis_angle_to_matrix(dR_aa) @ R0_t
    s = s0 * torch.exp(ds)
    y = torch.einsum('vij,nj->vni', Re @ R.T[None], X - (t0_t + dt)) + (s * te)[:, None, :]
    x = torch.einsum('vij,vnj->vni', Kv, y)
    return x[..., :2] / x[..., 2:3]


# profile silhouette targets: the face-side extreme foreground column per row, eyebrow..chin band (fixed at the start)
sil = {}
with torch.no_grad():
    uv0, jaw0, nose0, head0 = project(pts), project(jaw_pts), project(nose_pt[None])[:, 0], project(head_pt[None])[:, 0]
for vi, k in enumerate(frames):
    if args.w_sil <= 0 or not side[vi]:
        continue
    m = cv2.imread(osp.join(root_path, 'masks', k + '.png'), cv2.IMREAD_GRAYSCALE) > 0
    face_dir = 1 if nose0[vi, 0] > head0[vi, 0] else -1
    r0, r1 = int(uv0[vi][is_face][:, 1].min().item()), int(jaw0[vi][:, 1].max().item())
    cpts = []
    for r in range(max(r0, 0), min(r1, res - 1), 2):
        xs = np.where(m[r])[0]
        if len(xs):
            cpts.append((xs.max() if face_dir > 0 else xs.min(), r))
    if len(cpts) > 10:
        sil[vi] = torch.FloatTensor(cpts).to(dev)


def errors():
    e = torch.sqrt(((project(pts) - obs) ** 2).sum(-1) + 1e-8)
    def m(mask_v, mask_n):
        c = conf * mask_n[None].float() * mask_v[:, None].float()
        return float((e * c).sum() / c.sum().clamp(min=1))
    d = {'face_px': m(face_vis, is_face), 'ear_side_px': m(side, is_ear)}
    if sil:
        fv = project(face_verts)
        d['silhouette_px'] = float(np.mean([torch.cdist(sil[vi], fv[vi]).min(1).values.mean().item() for vi in sil]))
    return d


with torch.no_grad():
    err0 = errors()
optim = torch.optim.Adam([dR_aa, dt, ds], lr=1e-3)
for it in range(args.itr):
    optim.zero_grad()
    e = torch.sqrt(((project(pts) - obs) ** 2).sum(-1) + 1e-8)
    loss = (e * w_face).sum() / w_face.sum().clamp(min=1) + w_ear * (e * w_ears).sum() / w_ears.sum().clamp(min=1)
    if sil:
        fv = project(face_verts)
        loss = loss + args.w_sil * torch.stack([torch.cdist(sil[vi], fv[vi]).min(1).values.mean() for vi in sil]).mean()
    loss.backward()
    optim.step()
with torch.no_grad():
    err1 = errors()
    R = (axis_angle_to_matrix(dR_aa) @ R0_t).cpu().numpy().astype(np.float64)
    s = s0 * float(torch.exp(ds))
    t = (t0_t + dt).cpu().numpy().astype(np.float64)
print('[orbit cam] init -> refined: ' + ', '.join('%s %.2f -> %.2f' % (k, err0[k], err1[k]) for k in err0))
print('[orbit cam] refinement: %.2f deg, %.1f mm, scale %.3f -> %.3f' % (np.degrees(np.linalg.norm(dR_aa.detach().cpu().numpy())), np.linalg.norm(dt.detach().cpu().numpy()) * 1000, s0, s))

# ---- per-frame cameras, params and meshes (the mesh in camera coordinates, as fit_wo_id_opt.py writes it: vis.py,
# unwrap.py reads it for every frame of a split) ----
from pytorch3d.io import save_ply
for d in ('cam_params', 'smplx_optimized/smplx_params', 'smplx_optimized/meshes'):
    os.makedirs(osp.join(root_path, d), exist_ok=True)
V = verts.cpu().numpy().astype(np.float64)
faces = torch.LongTensor(smflix.face.astype(np.int64))
for vi, k in enumerate(frames):
    R_p, t_p = view_transform(cams[k]['cam2world'], s, R, t)
    focal, princpt = pixel_intrinsics(cams[k]['intrinsics'], res)
    with open(osp.join(root_path, 'cam_params', k + '.json'), 'w') as f:
        json.dump({'R': np.eye(3).tolist(), 't': [0.0, 0.0, 0.0], 'focal': focal, 'princpt': princpt}, f)
    with open(osp.join(root_path, 'smplx_optimized', 'smplx_params', k + '.json'), 'w') as f:
        json.dump(rigid_params(params0, R_p, t_p, j0), f)
    save_ply(osp.join(root_path, 'smplx_optimized', 'meshes', k + '.ply'), torch.FloatTensor((R_p @ V.T).T + t_p), faces)

# sanity: the rigidly moved params must reproduce R_p X + t_p through the layer (the frame the cameras assume).
# compared on the vertices: the 17 face-contour landmark joints are re-selected by head yaw and are not rigid
k = frames[0]
R_p, t_p = view_transform(cams[k]['cam2world'], s, R, t)
chk = json.load(open(osp.join(root_path, 'smplx_optimized', 'smplx_params', k + '.json')))
out_k = forward(root_pose=torch.FloatTensor(chk['root_pose']).to(dev).view(1, 3), trans=torch.FloatTensor(chk['trans']).to(dev).view(1, 3))
gap = np.abs(out_k.vertices[0].cpu().numpy() - ((R_p @ V.T).T + t_p)).max()
assert gap < 1e-3, 'rigid_params does not reproduce the view transform (max vertex gap %.4f m)' % gap
with open(osp.join(root_path, 'orbit_calibration.json'), 'w') as f:
    json.dump({'scale': s, 'R': R.tolist(), 't': t.tolist(), 'init': {'scale': s0, 'R': R0.tolist(), 't': t0.tolist()},
               'errors_init': err0, 'errors_refined': err1, 'ear_weight': w_ear, 'ear_score': ear_score, 'rest_pelvis': j0.tolist()}, f, indent=1)
print('[orbit cam] %d frames done -> %s (joint gap %.2e m)' % (len(frames), root_path, gap))
