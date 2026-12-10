import os
import shutil
import os.path as osp
import sys
import argparse
from glob import glob

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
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
        print('something bad happened when running ' + stage + ' (run_motion.py). terminate the script.')
        sys.exit(1)
    os.chdir(cur_path)

# turn a driving video into a motion_* asset (smplx_params/, keypoints_whole_body/, frame_idx_list_v2.txt),
# the input run_generated.py's prepare_video.py reads. root_path is a motion_* directory holding video.mp4
args = parse_args()
root_path = args.root_path
cur_path = osp.dirname(osp.abspath(__file__))
prepare_path = osp.join(cur_path, 'prepare_training_video_generation')
sapiens_path = osp.join(cur_path, 'sapiens/lite/scripts/demo/torchscript')

# extract frames
run('python extract_frames.py --root_path ' + root_path,
    'extract frames', prepare_path, osp.join(root_path, 'images', '0.png'))

# SMFLIX (get per-frame SMPLX parameters)
run('python run_smflix.py --root_path ' + root_path,
    'SMFLIX', cur_path, osp.join(root_path, 'cam_params', '0.json')) # run_smflix.py enters SMFLIX by itself

# sapiens (keypoints). saved as-is: prepare_video.py crops and rescales them itself
run('python run_sapiens_kpt.py --root_path ' + root_path + ' --vis_format video',
    'sapiens pose', sapiens_path, osp.join(root_path, 'keypoints_whole_body', '0.json'))

# lay the outputs out the way prepare_video.py reads them. only the poses survive: it zeroes the face,
# flattens the hands, re-optimizes the translation and takes the shape from the subject's 'captured'
smplx_param_path = osp.join(root_path, 'smplx_params')
if not osp.isdir(smplx_param_path):
    shutil.move(osp.join(root_path, 'smplx_init'), smplx_param_path)
frame_idx_list = sorted([int(osp.basename(x)[:-5]) for x in glob(osp.join(smplx_param_path, '*.json'))])
assert frame_idx_list, 'No smplx parameters found in ' + smplx_param_path

# run_smflix.py skips frames with no detection, so smplx_params is a subset of keypoints_whole_body.
# the other way around means sapiens failed, and prepare_video.py would only notice at get_tgt_motion
for frame_idx in frame_idx_list:
    kpt_path = osp.join(root_path, 'keypoints_whole_body', str(frame_idx) + '.json')
    assert osp.isfile(kpt_path), 'missing ' + kpt_path

# prepare_video.py renumbers its outputs 0..N-1, so this list indexes those, not the frames above.
# it is copied to the generated split and read by avatar/data/dataset.py to pick training frames
with open(osp.join(root_path, 'frame_idx_list_v2.txt'), 'w') as f:
    f.write('\n'.join([str(x) for x in range(len(frame_idx_list))]))
print('%d frames ready in %s' % (len(frame_idx_list), root_path))