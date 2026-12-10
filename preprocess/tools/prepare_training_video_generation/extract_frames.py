import os
import shutil
from glob import glob
import os.path as osp
import argparse
import cv2
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args

def extract_frames(root_path):
    """Split video.mp4 into images/$FRAME_IDX.png, the layout the rest of the pipeline expects."""
    video_path = osp.join(root_path, 'video.mp4')
    save_path = osp.join(root_path, 'images')
    os.makedirs(save_path, exist_ok=True)
    for x in glob(osp.join(save_path, '*')):
        shutil.rmtree(x) if osp.isdir(x) else os.remove(x)

    vidcap = cv2.VideoCapture(video_path)
    frame_num = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert frame_num > 0, 'cannot read ' + video_path

    keep = None
    frame_num_path = osp.join(root_path, 'frame_num.txt')
    if osp.isfile(frame_num_path):
        with open(frame_num_path) as f:
            keep_num = int(f.read().split()[0])
        assert 0 < keep_num <= frame_num, 'frame_num.txt asks for %d frames but the video has %d' % (keep_num, frame_num)
        keep = set(np.linspace(0, frame_num-1, keep_num).round().astype(np.int64).tolist())
        print('sample %d frames out of %d' % (len(keep), frame_num))

    frame_idx, save_idx = 0, 0
    success, frame = vidcap.read()
    while success:
        print(str(frame_idx) + '/' + str(frame_num), end='\r')
        if (keep is None) or (frame_idx in keep):
            cv2.imwrite(osp.join(save_path, str(save_idx) + '.png'), frame)
            save_idx += 1
        success, frame = vidcap.read()
        frame_idx += 1
    vidcap.release()
    print('extracted %d frames' % save_idx)

args = parse_args()
extract_frames(args.root_path)