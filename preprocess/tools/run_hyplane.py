"""HyPlaneHead orbit driver: side / back views of the captured head, appended to a LivePortrait head split.

    python run_hyplane.py --root_path $ABS_SUBJECT_ROOT [--split generated_face_0] [--frame_offset 10000]

Run after the split's LivePortrait pipeline (run_generated_face.py) is complete: its SMFLIX / crop-camera / fitting
stages walk every frame of the split, so the orbit frames are staged in <split>/hyplane/ and merged last.
  1. run_hyplane_pti.py        captured/hyplane/           PTI of the SUPIR face crop (once per subject)
  2. run_hyplane_orbit.py      <split>/hyplane/images/     yaw 0 (calibration only) + 90..270 step YAW_STEP, pitch 0
  3. run_rvm.py, run_sapiens_{kpt,depth,normal,seg}.py on the staging dir (they read images/ + masks/)
  4. set_orbit_camera.py       cameras (R = I) + per-frame params + meshes, the captured fit rigidly moved into each view,
     then vis.py mesh overlays (renders/) like every other split
  5. merge: staged frame k >= 1 becomes split frame frame_offset + k - 1 in images/ masks/ depths/ normals/ segs/
     keypoints_whole_body/ cam_params/ smplx_optimized/{smplx_params,meshes,renders}/, appended to frame_idx_list.txt.
     The yaw-0 frame stays in the staging dir; yaws live in <split>/hyplane/hyplane_cameras.json
Every stage skips when its output exists (same run() as run_generated_face.py); the merge is marked by
<split>/hyplane/.merged. frame_offset keeps the orbit frames apart from the LivePortrait ones (0..N-1) whatever N is,
and makes them easy to tell apart by index; nothing needs the indices to be contiguous.
"""
import os
import os.path as osp
import sys
import json
import shutil
import argparse

YAW_STEP = 4 # yaw 90..270 in this step: 46 orbit frames join the split

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--split', type=str, default='generated_face_0')
    parser.add_argument('--frame_offset', type=int, default=10000)
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args


def run(cmd, stage, work_path, out_path):
    """Run one stage from work_path, unless out_path is already there."""
    if osp.isfile(out_path):
        print('skip ' + stage + ': ' + out_path + ' is already there')
        return
    os.chdir(work_path)
    print(cmd)
    result = os.system(cmd)
    if (result != 0):
        print('something bad happened when running ' + stage + ' (run_hyplane.py). terminate the script.')
        sys.exit(1)
    os.chdir(cur_path)


args = parse_args()
root_path = args.root_path
cur_path = osp.dirname(osp.abspath(__file__))
prepare_path = osp.join(cur_path, 'prepare_training_video_generation')
sapiens_path = osp.join(cur_path, 'sapiens/lite/scripts/demo/torchscript')
split_path = osp.join(root_path, args.split)
stage_path = osp.join(split_path, 'hyplane')
assert osp.isfile(osp.join(split_path, 'frame_idx_list.txt')), args.split + ' is not complete (no frame_idx_list.txt). run run_generated_face.py first'

# 1-2. PTI, orbit renders
run('python run_hyplane_pti.py --root_path ' + root_path,
    'HyPlaneHead PTI', cur_path, osp.join(root_path, 'captured', 'hyplane', 'finetuned_generator.pkl'))
run('python run_hyplane_orbit.py --root_path ' + root_path + ' --split ' + args.split + ' --yaw_step ' + str(YAW_STEP),
    'HyPlaneHead orbit', cur_path, osp.join(stage_path, 'images', '0.png'))

# 3. masks, keypoints, depth / normal / seg on the staged frames (the same tools and options as run_generated_face.py)
run('python run_rvm.py --root_path ' + stage_path,
    'RobustVideoMatting', osp.join(cur_path, 'RobustVideoMatting'), osp.join(stage_path, 'masks', '0.png'))
run('python run_sapiens_kpt.py --root_path ' + stage_path + ' --vis_format video',
    'sapiens pose', sapiens_path, osp.join(stage_path, 'keypoints_whole_body', '0.json'))
run('python run_sapiens_depth.py --root_path ' + stage_path + ' --vis_format video',
    'sapiens depth', sapiens_path, osp.join(stage_path, 'depths', '0.npy'))
run('python run_sapiens_normal.py --root_path ' + stage_path + ' --vis_format video',
    'sapiens normal', sapiens_path, osp.join(stage_path, 'normals', '0.npy'))
run('python run_sapiens_seg.py --root_path ' + stage_path + ' --vis_format video',
    'sapiens segmentation', sapiens_path, osp.join(stage_path, 'segs', '0.png'))

# 4. cameras + params + meshes, then the mesh overlays (renders/), like every other split
run('python set_orbit_camera.py --root_path ' + stage_path,
    'orbit camera', prepare_path, osp.join(stage_path, 'cam_params', '0.json'))
run('python vis.py --root_path ' + stage_path,
    'visualizing the orbit fit', prepare_path, osp.join(stage_path, 'smplx_optimized', 'renders', '0.jpg'))

# 5. merge into the split
FILES = (('images', '%d.png'), ('masks', '%d.png'), ('depths', '%d.npy'), ('depths', '%d_mask.npy'), ('normals', '%d.npy'),
         ('normals', '%d_mask.npy'), ('segs', '%d.png'), ('segs', '%d.npy'), ('segs', '%d_seg.npy'),
         ('keypoints_whole_body', '%d.json'), ('cam_params', '%d.json'), ('smplx_optimized/smplx_params', '%d.json'),
         ('smplx_optimized/meshes', '%d.ply'), ('smplx_optimized/renders', '%d.jpg'))
marker = osp.join(stage_path, '.merged')
if osp.isfile(marker):
    print('skip merge: ' + marker + ' is already there')
else:
    with open(osp.join(stage_path, 'hyplane_cameras.json')) as f:
        cams = json.load(f)
    merged = []
    for k in sorted(cams, key=int):
        if cams[k]['calib_only']:
            continue
        idx = args.frame_offset + int(k) - 1
        for sub, pattern in FILES:
            src = osp.join(stage_path, sub, pattern % int(k))
            assert osp.isfile(src), 'missing ' + src
            os.makedirs(osp.join(split_path, sub), exist_ok=True)
            shutil.copy2(src, osp.join(split_path, sub, pattern % idx))
        merged.append(idx)
    with open(osp.join(split_path, 'frame_idx_list.txt')) as f:
        frame_idx_list = [int(x) for x in f.read().split()]
    assert not set(merged) & set(frame_idx_list), 'frame_offset collides with the split'
    with open(osp.join(split_path, 'frame_idx_list.txt'), 'w') as f:
        f.write('\n'.join(str(x) for x in frame_idx_list + merged))
    with open(marker, 'w') as f:
        f.write('\n'.join(str(x) for x in merged))
    print('merged %d orbit frames into %s as %d..%d' % (len(merged), args.split, merged[0], merged[-1]))
