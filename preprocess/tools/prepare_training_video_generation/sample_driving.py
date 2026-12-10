import os
import os.path as osp
import argparse
import numpy as np
import cv2
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--driving_path', type=str, dest='driving_path')
    parser.add_argument('--save_path', type=str, dest='save_path')
    parser.add_argument('--frame_num', type=int, dest='frame_num')
    args = parser.parse_args()
    assert args.driving_path, "Please set driving_path."
    assert args.save_path, "Please set save_path."
    assert args.frame_num, "Please set frame_num."
    return args

def sample_driving(driving_path, save_path, frame_num):
    """Resample a driving video down to frame_num evenly spaced frames.

    LivePortrait has no frame count option: with an image source it animates one frame per driving
    frame, so the driving video is the only place to set how many frames get generated. Keeps the
    original fps, so the result plays faster rather than shorter.
    """
    vidcap = cv2.VideoCapture(driving_path)
    total = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = vidcap.get(cv2.CAP_PROP_FPS)
    width = int(vidcap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(vidcap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    assert total > 0, 'cannot read ' + driving_path
    assert frame_num <= total, 'asked for %d frames but the driving video has %d' % (frame_num, total)

    # linspace rather than a stride: it covers the whole span and spreads the rounding error, where
    # a stride of total//frame_num drops the tail
    keep = set(np.linspace(0, total - 1, frame_num).round().astype(np.int64).tolist())
    print('sample %d frames out of %d' % (len(keep), total))

    os.makedirs(osp.dirname(save_path), exist_ok=True)
    video_save = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    # read sequentially: seeking with CAP_PROP_POS_FRAMES only lands on keyframes in a compressed video
    for frame_idx in tqdm(range(total), desc='sample driving'):
        success, frame = vidcap.read()
        if not success:
            break
        if frame_idx in keep:
            video_save.write(frame)
    video_save.release()
    vidcap.release()

args = parse_args()
sample_driving(args.driving_path, args.save_path, args.frame_num)