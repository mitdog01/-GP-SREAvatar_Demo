"""Single-view PTI of the subject's head against HyPlaneHead: the SUPIR face crop becomes an EG3D-aligned target, and
PTI gives a pivot w plus a fine-tuned generator, the identity run_hyplane_orbit.py renders from any yaw.

    python run_hyplane_pti.py --root_path $ABS_SUBJECT_ROOT [--steps_w 500] [--steps_pti 350]

Reads captured/face_crops/{images_sr/0_0.png, bbox/0.json} (run_generated_face.py's crop + SUPIR stages),
captured/masks/0.png and captured/keypoints_whole_body/0.json. Writes captured/hyplane/:
  aligned.png, aligned_mask.png, pti_target.png    the FFHQ-aligned crop, its mask, the white-background PTI target
  camera.json                                       the 25-d EG3D label of the target view and the 3DDFA pose behind it
  projected_w.npz, finetuned_generator.pkl          the PTI outputs (the HyPlaneHead pickle with G_ema replaced)

The alignment is PanoHead / FateAvatar's recipe as HeadEngine runs it: FFHQ quad from 68 iBUG landmarks, one 3DDFA_V2
pass on that crop to recenter / rescale the quad and to label the camera (HyPlaneHead's training labels come from the
same estimator; the SMFLIX head rotation disagrees with it by 5-9 deg, see utils/hyplane.py). The landmarks are the
captured Sapiens face keypoints (133[23:91] are in iBUG order) moved into the crop, and TDDFA takes them directly
(crop_policy 'landmark'), so no face detector is needed. PTI is the EG3D two-stage projector (w for steps_w, then
the generator for steps_pti; LPIPS on the local vgg16). third_modules/HyPlaneHead (+ its tddfa/) is resolved from
this file like RealDenseFace, no symlink; dnnlib / legacy / camera_utils are top-level names there.
"""
import os
import os.path as osp
import sys
import json
import copy
import pickle
import argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F

CUR_PATH = osp.dirname(osp.abspath(__file__))
ROOT = osp.dirname(osp.dirname(CUR_PATH))
HYP_PATH = osp.join(ROOT, 'third_modules', 'HyPlaneHead')
TDDFA_PATH = osp.join(HYP_PATH, 'tddfa')
sys.path.insert(0, osp.join(ROOT, 'preprocess', 'common'))
sys.path.insert(0, osp.join(ROOT, 'preprocess', 'main'))
sys.path.insert(0, HYP_PATH)
import dnnlib  # noqa: E402  (HyPlaneHead)
import legacy  # noqa: E402
from camera_utils import LookAtPoseSampler  # noqa: E402
from utils.eg3d_crop import eg3dcamparams, get_crop_bound, crop_image, crop_final, warp_like, P2sRt, matrix2angle  # noqa: E402
from utils.hyplane import EG3D_RADIUS  # noqa: E402

CKPT_PATH = osp.join(HYP_PATH, 'weights', 'hyplanehead-ckpt.pkl')
VGG_PATH = osp.join(HYP_PATH, 'weights', 'vgg16.pt')
FACE_START, FACE_END = 23, 91  # Sapiens COCO-wholebody face keypoints = iBUG 68 in order


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--steps_w', type=int, default=500)
    parser.add_argument('--steps_pti', type=int, default=350)
    parser.add_argument('--lr_w', type=float, default=0.1)
    parser.add_argument('--lr_pti', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=303)
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args


def load_tddfa(gpu_mode=True):
    """3DDFA_V2's TDDFA with a sys.path / cwd shim: it imports top-level models / utils and its config paths are
    relative to its dir. this repository's own utils package is shielded during the import and put back afterwards, and the
    global autograd switch TDDFA.__init__ turns off is restored for the PTI backward (same shim as HeadEngine)."""
    import yaml
    saved_path, saved_cwd, prev_grad = list(sys.path), os.getcwd(), torch.is_grad_enabled()
    shielded = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split('.')[0] in ('models', 'utils')}
    try:
        sys.path.insert(0, TDDFA_PATH)
        os.chdir(TDDFA_PATH)
        from TDDFA import TDDFA  # noqa: E402  (resolved from tddfa/)
        with open('configs/mb1_120x120.yml') as f:
            cfg_t = yaml.load(f, Loader=yaml.SafeLoader)
        tddfa = TDDFA(gpu_mode=gpu_mode, **cfg_t)
    finally:
        os.chdir(saved_cwd)
        sys.path[:] = saved_path
        for k in list(sys.modules):
            if k.split('.')[0] in ('models', 'utils'):
                del sys.modules[k]
        sys.modules.update(shielded)
        torch.set_grad_enabled(prev_grad)
    return tddfa


# ---- alignment: SUPIR face crop -> EG3D/FFHQ target + camera label ----
def align(cap_path, out_path):
    img = cv2.imread(osp.join(cap_path, 'face_crops', 'images_sr', '0_0.png'))
    assert img is not None, 'run the crop + SUPIR stages of run_generated_face.py first'
    size = img.shape[0]
    with open(osp.join(cap_path, 'face_crops', 'bbox', '0.json')) as f:
        bbox = json.load(f)  # xywh in the captured image, square, may stick out of it
    with open(osp.join(cap_path, 'keypoints_whole_body', '0.json')) as f:
        kpt = np.array(json.load(f), dtype=np.float32)
    lm68 = (kpt[FACE_START:FACE_END, :2] - np.array(bbox[:2], dtype=np.float32)) * (size / bbox[2])
    quad, quad_c, quad_x, quad_y = get_crop_bound(lm68, 'ffhq')

    # one pass of PanoHead's quad recentering: 3DDFA on the quad crop gives the face pose (the camera label) and how
    # far the face sits from the crop center / from the canonical size
    tddfa = load_tddfa()
    bound = np.array([[0, 0], [0, size - 1], [size - 1, size - 1], [size - 1, 0]], dtype=np.float32)
    mat = cv2.getAffineTransform(quad[:3], bound[:3])
    crop = crop_image(img, mat, size, size)
    lm_crop = (mat @ np.concatenate([lm68, np.ones((68, 1), dtype=np.float32)], 1).T).T
    with torch.no_grad():
        param_lst, roi_box_lst = tddfa(crop, [lm_crop.T], crop_policy='landmark')
    param, roi = param_lst[0], roi_box_lst[0]
    P = param[:12].reshape(3, -1)
    s_rel, R, t3d = P2sRt(P)
    pose = [p * 180 / np.pi for p in matrix2angle(R)]
    u = tddfa.bfm.u.reshape(3, -1, order='F')
    t3d = t3d + (P[:, :3] @ np.array([0, 0, 0.5 * u[2].mean()]).reshape(3, 1)).reshape(3)
    sx, sy, ex, ey = roi
    t3d[0] = (t3d[0] - 1) * (ex - sx) / tddfa.size + sx
    t3d[1] = (tddfa.size - t3d[1]) * (ey - sy) / tddfa.size + sy
    t3d[0] = (t3d[0] - 0.5 * (size - 1)) / (0.5 * (size - 1))
    t3d[1] = -(t3d[1] - 0.5 * (size - 1)) / (0.5 * (size - 1))
    t3d[2] = 0
    s = ((ex - sx) / (size - 1) + (ey - sy) / (size - 1)) / 2 * s_rel * 2000
    assert 0.7 <= s <= 1.3 and abs(t3d[0]) <= 1 and abs(t3d[1]) <= 1, 'the 3DDFA pass rejected the crop (s %.2f, t3d %s)' % (s, t3d)
    assert abs(pose[0]) <= 90 and abs(pose[1]) <= 80 and abs(pose[2]) <= 50, 'the 3DDFA pass rejected the pose %s' % pose
    c = quad_c + quad_x * t3d[0] - quad_y * t3d[1]
    x, y = quad_x * s, quad_y * s
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y]).astype(np.float32)
    Pmat = np.eye(4)
    Pmat[:3, :3] = R
    label = eg3dcamparams(Pmat.flatten())

    aligned = crop_final(img, size=size, quad=quad)
    assert aligned is not None, 'the face is too small in the crop for the FFHQ alignment'
    # the captured mask through the same crop box (zero-padded like crop_face.py) and the same warp
    mask_cap = cv2.imread(osp.join(cap_path, 'masks', '0.png'), cv2.IMREAD_GRAYSCALE)
    h, w = mask_cap.shape
    x0, y0 = max(bbox[0], 0), max(bbox[1], 0)
    x1, y1 = min(bbox[0] + bbox[2], w), min(bbox[1] + bbox[3], h)
    mask_crop = np.zeros((bbox[3], bbox[2]), dtype=np.uint8)
    mask_crop[y0 - bbox[1]:y1 - bbox[1], x0 - bbox[0]:x1 - bbox[0]] = mask_cap[y0:y1, x0:x1]
    # the captured mask is a few hundred px wide, so its upscaled edge is a staircase: feather it (linear resize +
    # blur) and composite softly, or PTI learns the steps as the hair line
    mask_crop = cv2.resize(mask_crop, (size, size), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(warp_like(mask_crop, quad, size).astype(np.float32) / 255., (0, 0), size / 256.)[:, :, None]
    target = (aligned * alpha + 255 * (1 - alpha)).clip(0, 255).astype(np.uint8)
    cv2.imwrite(osp.join(out_path, 'aligned.png'), aligned)
    cv2.imwrite(osp.join(out_path, 'aligned_mask.png'), (alpha[:, :, 0] > 0.5).astype(np.uint8) * 255)
    cv2.imwrite(osp.join(out_path, 'pti_target.png'), target)
    with open(osp.join(out_path, 'camera.json'), 'w') as f:
        json.dump({'label': label.tolist(), 'pose_deg': pose, 'scale': float(s), 't3d': t3d.tolist(), 'quad': quad.tolist()}, f)
    print('[align] 3DDFA pose %s deg, quad scale %.3f, shift %s' % (np.round(pose, 1).tolist(), s, np.round(t3d[:2], 3).tolist()))
    return target, label


# ---- PTI: the EG3D two-stage projector ----
def lpips_features(vgg16, img):
    """img in [-1,1] -> vgg16 LPIPS features at 256."""
    x = (img + 1) * (255 / 2)
    if x.shape[2] > 256:
        x = F.interpolate(x, size=(256, 256), mode='area')
    return vgg16(x, resize_images=False, return_lpips=True)


def project(G, target, c, vgg16, num_steps, lr0, device, w_avg_samples=10000, initial_noise_factor=0.05,
            lr_rampdown_length=0.25, lr_rampup_length=0.05, noise_ramp_length=0.75):
    """Stage 1: the pivot w of the target under camera c, from the W mean. Returns [1, num_ws, C]."""
    G = copy.deepcopy(G).eval().requires_grad_(False).to(device)
    z_samples = np.random.RandomState(123).randn(w_avg_samples, G.z_dim)
    pivot = torch.tensor(G.rendering_kwargs.get('avg_camera_pivot', [0, 0, 0]), device=device).float()
    radius = G.rendering_kwargs.get('avg_camera_radius', EG3D_RADIUS)
    cam2world = LookAtPoseSampler.sample(3.14 / 2, 3.14 / 2, pivot, radius=radius, device=device)
    intrinsics = torch.tensor([[4.2647, 0, 0.5], [0, 4.2647, 0.5], [0, 0, 1]], device=device)
    c_samples = torch.cat([cam2world.reshape(-1, 16), intrinsics.reshape(-1, 9)], 1)
    w_samples = G.mapping(torch.from_numpy(z_samples).to(device), c_samples.repeat(w_avg_samples, 1))
    w_samples = w_samples[:, :1, :].cpu().numpy().astype(np.float32)
    w_avg = np.mean(w_samples, axis=0, keepdims=True)
    w_std = (np.sum((w_samples - w_avg) ** 2) / w_avg_samples) ** 0.5
    w_avg = torch.tensor(w_avg, dtype=torch.float32, device=device).repeat(1, G.backbone.mapping.num_ws, 1)
    w_opt = w_avg.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([w_opt], betas=(0.9, 0.999), lr=lr0)

    target_images = target.unsqueeze(0).to(device).float() / 255.0 * 2 - 1
    target_features = lpips_features(vgg16, target_images)
    for step in range(num_steps):
        t = step / num_steps
        w_noise_scale = w_std * initial_noise_factor * max(0.0, 1.0 - t / noise_ramp_length) ** 2
        lr_ramp = min(1.0, (1.0 - t) / lr_rampdown_length)
        lr_ramp = 0.5 - 0.5 * np.cos(lr_ramp * np.pi)
        lr_ramp = lr_ramp * min(1.0, t / lr_rampup_length)
        for pg in optimizer.param_groups:
            pg['lr'] = lr0 * lr_ramp
        ws = w_opt + torch.randn_like(w_opt) * w_noise_scale
        synth = G.synthesis(ws, c=c, noise_mode='const')['image']
        perc_loss = (target_features - lpips_features(vgg16, synth)).square().sum(1).mean()
        mse_loss = (target_images - synth).square().mean()
        w_norm_loss = (w_opt - w_avg).square().mean()
        loss = 0.1 * mse_loss + perc_loss + 1.0 * w_norm_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == num_steps - 1:
            print('[project] %4d/%d mse %.3f perc %.3f wnorm %.3f' % (step + 1, num_steps, mse_loss, perc_loss, w_norm_loss))
    return w_opt.detach()


def project_pti(G, target, w_pivot, c, vgg16, num_steps, lr0, device):
    """Stage 2: fine-tune the generator around the pivot. Returns the tuned G (eval, cpu)."""
    G = copy.deepcopy(G).train().requires_grad_(True).to(device)
    optimizer = torch.optim.Adam(G.parameters(), betas=(0.9, 0.999), lr=lr0)
    target_images = target.unsqueeze(0).to(device).float() / 255.0 * 2 - 1
    target_features = lpips_features(vgg16, target_images)
    for step in range(num_steps):
        synth = G.synthesis(w_pivot, c=c, noise_mode='const')['image']
        perc_loss = (target_features - lpips_features(vgg16, synth)).square().sum(1).mean()
        mse_loss = (target_images - synth).square().mean()
        loss = 0.1 * mse_loss + perc_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == num_steps - 1:
            print('[pti] %4d/%d mse %.3f perc %.3f' % (step + 1, num_steps, mse_loss, perc_loss))
    return G.eval().requires_grad_(False).cpu()


# ---- main ----
args = parse_args()
cap_path = osp.join(args.root_path, 'captured')
out_path = osp.join(cap_path, 'hyplane')
os.makedirs(out_path, exist_ok=True)
target_bgr, label = align(cap_path, out_path)

device = torch.device('cuda')
torch.manual_seed(args.seed)
np.random.seed(args.seed)
print('[pti] loading HyPlaneHead from ' + CKPT_PATH)
with dnnlib.util.open_url(CKPT_PATH) as f:
    network_data = legacy.load_network_pkl(f)
G = network_data['G_ema'].to(device)
with open(VGG_PATH, 'rb') as f:
    vgg16 = torch.jit.load(f).eval().to(device)

# the target at the generator resolution (the aligned crop is square already)
target = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2RGB)
if target.shape[0] != G.img_resolution:
    target = cv2.resize(target, (G.img_resolution, G.img_resolution), interpolation=cv2.INTER_AREA)
target = torch.from_numpy(target.transpose(2, 0, 1).copy())
c = torch.from_numpy(np.asarray(label, dtype=np.float32)[None]).to(device)

w_pivot = project(G, target, c, vgg16, args.steps_w, args.lr_w, device)
G_final = project_pti(G, target, w_pivot, c, vgg16, args.steps_pti, args.lr_pti, device)
np.savez(osp.join(out_path, 'projected_w.npz'), w=w_pivot.cpu().numpy())
network_data['G_ema'] = G_final
with open(osp.join(out_path, 'finetuned_generator.pkl'), 'wb') as f:
    pickle.dump(network_data, f)
print('[pti] done -> ' + out_path)
