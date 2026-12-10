import os
import os.path as osp
from glob import glob
import cv2
import sys
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str)
    parser.add_argument('--data_format', type=str)
    args = parser.parse_args()
    assert args.root_path
    assert args.data_format in ['image', 'video']
    return args

args = parse_args()
root_path, data_format = args.root_path, args.data_format
cur_path = osp.dirname(osp.abspath(__file__))

def run(cmd, stage, work_path, out_path): # same as preprocess/tools/run_motion.py
    """Run one stage from work_path, unless out_path is already there."""
    if osp.isfile(out_path):
        print('skip ' + stage + ': ' + out_path + ' is already there')
        return
    os.chdir(work_path)
    print(cmd)
    result = os.system(cmd)
    if (result != 0):
        print('something bad happened when running ' + stage + '. terminate the script.')
        sys.exit()
    os.chdir(cur_path)

# extract frames
if data_format == 'video' and osp.isfile(osp.join(root_path, 'images', '0.png')):
    print('skip extract frames: ' + osp.join(root_path, 'images', '0.png') + ' is already there')
elif data_format == 'video':
    os.makedirs(osp.join(root_path, 'images'), exist_ok=True)
    vidcap = cv2.VideoCapture(osp.join(root_path, 'video.mp4'))
    frame_num = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    success, frame = vidcap.read()
    frame_idx = 0
    while success:
        print('Extracting frames from video.mp4... ' + str(frame_idx) + '/' + str(frame_num), end='\r')
        cv2.imwrite(osp.join(root_path, 'images', str(frame_idx) + '.png'), frame)
        success, frame = vidcap.read()
        frame_idx += 1

# remove unnecessary frames
if osp.isfile(osp.join(root_path, 'valid_frame_list.txt')):
    with open(osp.join(root_path, 'valid_frame_list.txt')) as f:
        frame_idx_list = [int(x) for x in f.readlines()]
    img_path_list = glob(osp.join(root_path, 'images', '*.png'))
    for img_path in img_path_list:
        frame_idx = int(osp.basename(img_path)[:-4])
        if frame_idx not in frame_idx_list:
            os.remove(img_path)

# run SMFLIX (per-frame SMFLIX parameters, face included)
run('python ' + osp.join(cur_path, '..', 'preprocess', 'tools', 'run_smflix.py') + ' --root_path ' + root_path,
    'SMFLIX', cur_path, osp.join(root_path, 'smflix_init', 'betas_head.json')) # written last, so a killed run is not skipped
os.chdir(cur_path)

# visualize smplx
run('python vis.py --root_path ' + root_path + ' --data_format ' + data_format, 'visualizing smplx meshes', cur_path, osp.join(root_path, 'smplx.mp4'))
