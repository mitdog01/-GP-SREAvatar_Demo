"""Wrapper around RealDenseFace: run its official tracker, then parse the result.

Stage 1 shells out to RealDenseFace's own track_video_offline.py, unmodified. It is fed
video.mp4 rather than images/, because VideoInput sorts a frame directory
lexicographically and the pipeline writes 0.png, 1.png, 10.png -- the directory would be
tracked in the order 0, 1, 10, 11, ..., 2, 20 and the temporal pass would see a scrambled
video.

Stage 2 turns the FLAME parameters into what the fitting actually consumes: for the head
vertices RDF can see, the pixel each one projects to and its depth relative to the head
joint. Both are one FLAME forward plus a projection away from what the tracker saves, and
identity/x are constants, so this is done once here instead of inside the fitting loop.
"""
import argparse
import os
import os.path as osp
import sys
from glob import glob

if os.name == 'nt':
    # the face detector compiles itself regardless of --no_compile (models/facebox/detector.py:78)
    # and inductor needs triton, which the Windows env drops
    os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')

CUR_PATH = osp.dirname(osp.abspath(__file__))
ROOT = osp.dirname(osp.dirname(CUR_PATH))
RDF_PATH = osp.join(ROOT, 'third_modules', 'RealDenseFace')
sys.path.insert(0, RDF_PATH)  # its packages (common, camera, models) are top-level names

import numpy as np  # noqa: E402

EYEBALL_START = 9383  # SMPL-X eyeball vertices; RDF weights that region differently


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--num_expressions', type=int, choices=(50, 100), default=100)
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args


def track(root_path, num_expressions):
    """Stage 1: RealDenseFace's own entry point, run from its own directory."""
    npz_path = osp.join(root_path, 'flame_params.npz')
    if osp.isfile(npz_path):
        print('skip tracking: ' + npz_path + ' is already there')
        return npz_path
    cmd = ('python track_video_offline.py --input ' + osp.join(root_path, 'video.mp4') +
           ' --output_npz ' + npz_path + ' --num_expressions ' + str(num_expressions) + ' --no_compile')
    os.chdir(RDF_PATH)
    print(cmd)
    if os.system(cmd) != 0:
        print('something bad happened when running RealDenseFace (run_realdenseface.py). terminate the script.')
        sys.exit(1)
    os.chdir(CUR_PATH)
    return npz_path


def head_vertex_idx():
    """Head vertices RDF fits reliably: its key region, minus the eyeballs."""
    key_faces = np.load(osp.join(RDF_PATH, 'weights', 'flame', 'flame_assets.npz'))['key_region_faces']
    flame_ids = np.load(osp.join(ROOT, 'third_modules/human_model_files/smflix/SMFLIX_NEUTRAL.npz'),
                        allow_pickle=True)['flame_ids']
    keep = np.zeros(len(flame_ids), bool)
    keep[np.unique(key_faces)] = True
    keep &= np.asarray([int(v) < EYEBALL_START for v in flame_ids])
    return np.where(keep)[0]


def main():
    args = parse_args()
    root_path = args.root_path
    npz_path = track(root_path, args.num_expressions)

    import torch
    import common.fix_chumpy  # noqa: F401  (must import before FLAME model load)
    from common.config import FLAMEConfig
    from models.flame.model import FLAME

    npz = np.load(npz_path)
    frame_idxs = sorted([int(osp.basename(x)[:-4]) for x in glob(osp.join(root_path, 'images', '*.png'))])
    assert npz['x'].shape[0] == len(frame_idxs), \
        'the tracker returned %d frames but images/ has %d' % (npz['x'].shape[0], len(frame_idxs))

    flame = FLAME(FLAMEConfig(flame_model_path=osp.join(RDF_PATH, 'weights', 'flame', 'flame2023.pkl'),
                              flame_assets_path=osp.join(RDF_PATH, 'weights', 'flame', 'flame_assets.npz'),
                              num_expressions=int(npz['num_expressions'])), device='cuda')
    vert_idx = head_vertex_idx()

    # RDF's camera in our convention: camera_rot is diag(1, -1, -1), so R^T (v - pos)
    # already lands on x-right / y-down / z-forward
    W, H = int(npz['image_width']), int(npz['image_height'])
    fov_y = np.radians(float(npz['camera_fov_y']))
    fov_x = 2 * np.arctan(np.tan(fov_y / 2) * W / H)
    focal = np.array([W / (2 * np.tan(fov_x / 2)), H / (2 * np.tan(fov_y / 2))])
    princpt = np.array([W / 2, H / 2])
    cam_rot, cam_pos = npz['camera_rot'].astype(np.float64), npz['camera_pos'].astype(np.float64)

    v_can, j_can = flame.calc_canonical(torch.from_numpy(npz['identity']).cuda())
    xs = torch.from_numpy(npz['x']).cuda()
    uv_all, z_all = [], []
    for row in range(xs.shape[0]):
        with torch.no_grad():
            verts, joints = flame.forward_from_canonical(v_can, j_can, xs[row:row + 1], return_joints=True)
        v_cam = (verts[0].cpu().numpy().astype(np.float64) - cam_pos) @ cam_rot
        j_cam = (joints[0].cpu().numpy().astype(np.float64) - cam_pos) @ cam_rot
        uv_all.append(np.stack([v_cam[vert_idx, 0] / v_cam[vert_idx, 2] * focal[0] + princpt[0],
                                v_cam[vert_idx, 1] / v_cam[vert_idx, 2] * focal[1] + princpt[1]], 1))
        z_all.append(v_cam[vert_idx, 2] - j_cam[3:5, 2].mean())  # FLAME joints 3, 4 = left / right eye

    # FLAME pose is 5 joints of axis-angle: global, neck, jaw, left eye, right eye
    eye_pose = npz['x'][:, int(npz['num_expressions']):][:, :15].reshape(-1, 5, 3)[:, 3:5]

    save_path = osp.join(root_path, 'face3d_gt.npz')
    np.savez(save_path,
             uv=np.asarray(uv_all, np.float32),          # (T, V, 2) in this split's image pixels
             z_rel=np.asarray(z_all, np.float32),        # (T, V) metres, relative to the head joint
             vert_idx=vert_idx.astype(np.int32),         # (V,) FLAME vertex indices
             eye_pose=eye_pose.astype(np.float32),       # (T, 2, 3) axis-angle, left then right
             frame_idx=np.asarray(frame_idxs, np.int32))
    print('saved ' + save_path)
    uv = np.asarray(uv_all)
    print('  %d frames, %d head vertices, image %dx%d' % (len(uv_all), len(vert_idx), W, H))
    print('  uv x[%.0f, %.0f] y[%.0f, %.0f], z_rel [%.4f, %.4f] m'
          % (uv[..., 0].min(), uv[..., 0].max(), uv[..., 1].min(), uv[..., 1].max(),
             np.min(z_all), np.max(z_all)))


if __name__ == '__main__':
    main()