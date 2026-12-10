"""Orbit renders of the PTI-inverted head (run_hyplane_pti.py): the camera circles the canonical head at a fixed pitch,
the head itself never changes, so every frame shares the captured fit.

    python run_hyplane_orbit.py --root_path $ABS_SUBJECT_ROOT [--split generated_face_0] [--yaw_start 90 --yaw_end 270 --yaw_step 2] [--pitch 0]

Writes the staging dir <split>/hyplane/:
  images/{k}.png          k = 0 is the yaw-0 frame, kept only to calibrate the cameras (set_orbit_camera.py);
                          k = 1.. are yaw_start..yaw_end (inclusive) in yaw_step, the frames that join the split
  hyplane_cameras.json    {k: {yaw_deg, pitch_deg, calib_only, cam2world (16), intrinsics (9), radius}}
Camera model as HyPlaneHead's gen_samples.py: pivot [0, 0, 0] (the head center; the checkpoint's avg_camera_pivot
[0, 0, 0.2] sits in front of the face and pushes profiles off-frame), fov 18.837, radius from the checkpoint.
Yaw convention: 0 = front, 90 = the head's right profile (nose to image right). Masks come from run_rvm.py later.
"""
import os
import os.path as osp
import sys
import json
import math
import argparse
import numpy as np
import torch
import PIL.Image

CUR_PATH = osp.dirname(osp.abspath(__file__))
ROOT = osp.dirname(osp.dirname(CUR_PATH))
HYP_PATH = osp.join(ROOT, 'third_modules', 'HyPlaneHead')
sys.path.insert(0, HYP_PATH)
import dnnlib  # noqa: E402  (HyPlaneHead)
import legacy  # noqa: E402
from camera_utils import LookAtPoseSampler, FOV_to_intrinsics  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--split', type=str, default='generated_face_0')
    parser.add_argument('--yaw_start', type=float, default=90.0)
    parser.add_argument('--yaw_end', type=float, default=270.0)
    parser.add_argument('--yaw_step', type=float, default=2.0)
    parser.add_argument('--pitch', type=float, default=0.0)
    parser.add_argument('--fov', type=float, default=18.837)
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args


args = parse_args()
pti_path = osp.join(args.root_path, 'captured', 'hyplane')
out_path = osp.join(args.root_path, args.split, 'hyplane')
os.makedirs(osp.join(out_path, 'images'), exist_ok=True)
device = torch.device('cuda')

w = torch.from_numpy(np.load(osp.join(pti_path, 'projected_w.npz'))['w']).to(device)
with dnnlib.util.open_url(osp.join(pti_path, 'finetuned_generator.pkl')) as f:
    G = legacy.load_network_pkl(f)['G_ema'].to(device)
radius = float(G.rendering_kwargs.get('avg_camera_radius', 2.7))
intrinsics = FOV_to_intrinsics(args.fov, device=device)
pivot = torch.zeros(3, device=device)
angle_p = math.radians(args.pitch)

yaws = [0.0] + np.arange(args.yaw_start, args.yaw_end + 1e-6, args.yaw_step).tolist()
cams = {}
for k, yaw in enumerate(yaws):
    angle_y = -math.radians(yaw)  # gen_samples.py sweeps 0 -> -180
    cam2world = LookAtPoseSampler.sample(math.pi / 2 + angle_y, math.pi / 2 + angle_p, pivot, radius=radius, device=device)
    c = torch.cat([cam2world.reshape(-1, 16), intrinsics.reshape(-1, 9)], 1)
    with torch.no_grad():
        img = G.synthesis(w, c)['image']  # [1, 3, 512, 512] in ~[-1, 1]
    u8 = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)[0].cpu().numpy()
    PIL.Image.fromarray(u8, 'RGB').save(osp.join(out_path, 'images', str(k) + '.png'))
    cams[str(k)] = {'yaw_deg': float(yaw), 'pitch_deg': args.pitch, 'calib_only': k == 0,
                    'cam2world': cam2world.reshape(16).tolist(), 'intrinsics': intrinsics.reshape(9).tolist(), 'radius': radius}
with open(osp.join(out_path, 'hyplane_cameras.json'), 'w') as f:
    json.dump(cams, f)
print('[orbit] %d frames (yaw 0 + %g..%g step %g, pitch %g) -> %s' % (len(yaws), args.yaw_start, args.yaw_end, args.yaw_step, args.pitch, out_path))
