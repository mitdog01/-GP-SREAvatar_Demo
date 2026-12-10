"""File handling and the model launcher shared by run_sapiens_{kpt,depth,normal,seg}.py.

run() does what pose_keypoints133.sh / depth.sh / normal.sh / seg.sh of this folder do for one GPU, without bash, so
that the wrappers run the same way on Windows and Linux.
"""
import os
import os.path as osp
import shutil
import subprocess
import sys
from glob import glob

LITE_PATH = osp.join(osp.dirname(osp.abspath(__file__)), '..', '..', '..') # sapiens/lite: the demo scripts run from here
DEMO_PATH = './scripts/demo/torchscript' # this folder, seen from LITE_PATH
CHECKPOINT = {
    'pose': 'sapiens_1b_coco_wholebody_best_coco_wholebody_AP_727_torchscript.pt2',
    'depth': 'sapiens_1b_render_people_epoch_88_torchscript.pt2',
    'normal': 'sapiens_1b_normal_render_people_epoch_115_torchscript.pt2',
    'seg': 'sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_torchscript.pt2',
}
DETECTION_CONFIG = '../pose/demo/mmdetection_cfg/rtmdet_m_640-8xb32_coco-person_no_nms.py'
DETECTION_CHECKPOINT = 'rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth'

def get_frame_idx(path, suffix_len=4):
    return int(osp.basename(path)[:-suffix_len])

def clear_dir(path):
    """rm -rf path/*"""
    for x in glob(osp.join(path, '*')):
        remove(x)

def remove(*paths):
    """rm -rf paths (glob patterns allowed)"""
    for pattern in paths:
        for x in glob(pattern) or [pattern]:
            if osp.isdir(x) and not osp.islink(x):
                shutil.rmtree(x, ignore_errors=True)
            elif osp.lexists(x):
                os.remove(x)

def copy_files(pattern, dst_dir):
    """cp pattern dst_dir/."""
    for x in glob(pattern):
        if osp.isfile(x):
            shutil.copy(x, osp.join(dst_dir, osp.basename(x)))

def move_files(pattern, dst_dir):
    """mv pattern dst_dir/. (an older file of the same name is replaced)"""
    for x in glob(pattern):
        dst = osp.join(dst_dir, osp.basename(x))
        remove(dst)
        shutil.move(x, dst)

def run(task, run_id, extra_args=()):
    """Run demo/vis_<task>.py on every image of input<run_id>/, writing to output_<task><run_id>/."""
    input_path = DEMO_PATH + '/input' + run_id
    output_path = DEMO_PATH + '/output_' + task + run_id
    names = sorted(x for x in os.listdir(osp.join(LITE_PATH, input_path)) if x.lower().endswith(('.jpg', '.png')))
    if not names:
        print('No images found. Check your input directory and permissions.')
        sys.exit(1)
    list_path = osp.join(LITE_PATH, input_path, 'image_paths_1.txt')
    with open(list_path, 'w') as f:
        f.write(''.join(input_path + '/' + x + '\n' for x in names))

    cmd = [sys.executable, 'demo/vis_' + task + '.py', DEMO_PATH + '/checkpoints/' + CHECKPOINT[task]]
    if task == 'pose':
        cmd += ['--num_keypoints', '133', '--det-config', DETECTION_CONFIG,
                '--det-checkpoint', DEMO_PATH + '/checkpoints/' + DETECTION_CHECKPOINT,
                '--radius', '2', '--kpt-thr', '0.3', '--thickness', '1']
    elif task in ('depth', 'normal'):
        cmd += ['--seg_dir', DEMO_PATH + '/output_seg' + run_id]
    cmd += ['--batch-size', '1', '--input', input_path + '/image_paths_1.txt', '--output-root=' + output_path] + list(extra_args)

    env = os.environ.copy()
    env.setdefault('CUDA_VISIBLE_DEVICES', '0') # one job on the GPU chosen by the caller
    env['TF_CPP_MIN_LOG_LEVEL'] = '2'
    print(' '.join(cmd))
    result = subprocess.run(cmd, cwd=LITE_PATH, env=env).returncode
    os.remove(list_path)
    if result != 0:
        print('something bad happened when running sapiens ' + task + '. terminate the script.')
        sys.exit(1)
    print('Results saved to ' + output_path)
