"""Build the closed-eye real anchor for a subject.

The avatar's eye colour is learned from one open-eye photo, so the Gaussians that sweep over the eye
when the lid shuts have never been told what they should look like closed. This produces the missing
half of the pair: the same face patch, same crop, same camera, same SMFLIX parameters, with only the
eyelid changed.

Two stages, each skipped when its output is already there:
  1. run_liveportrait_eye.py   LivePortrait eye retargeting on captured/face_patches/images/0.png
  2. fit_eyelid_closed.py      the SMFLIX eyelid value, from the lid contact point

No keypoints: the eyelid comes from the lid contact point, which is geometry, and Sapiens eye landmarks
barely move between an open and a closed eye anyway (1.2 px on citron), so they cannot pin it down.

Everything lands in captured/face_patches_closed/, which mirrors the face_patches layout so the
existing tools run on it unchanged.

    cd preprocess/tools
    python run_closed_anchor.py --root_path $ABS_SUBJECT_ROOT [--ratio 0.0] [--margin 0.10]
"""
import os
import os.path as osp
import sys
import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--ratio', type=float, dest='ratio', default=0.0)   # LivePortrait eye-OPEN ratio, 0 = shut
    parser.add_argument('--margin', type=float, dest='margin', default=0.10)  # added to the eyelid contact value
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
    if result != 0:
        print('something bad happened when running ' + stage + ' (run_closed_anchor.py). terminate the script.')
        sys.exit(1) # bare sys.exit() would report success
    os.chdir(cur_path)


args = parse_args()
root_path = args.root_path.rstrip('/')
subject_id = osp.basename(root_path)
cur_path = osp.dirname(osp.abspath(__file__))
closed_path = osp.join(root_path, 'captured', 'face_patches_closed')

assert osp.isfile(osp.join(root_path, 'captured', 'face_patches', 'images', '0.png')), \
    'no captured face patch; run run_captured.py first'

# LivePortrait: close the eye, keeping the crop and therefore the camera
run('python run_liveportrait_eye.py --root_path ' + root_path + ' --ratio ' + str(args.ratio) + ' --sweep',
    'LivePortrait eye retargeting', cur_path, osp.join(closed_path, 'images', '0.png'))

# the SMFLIX eyelid value for the generated image
run('python fit_eyelid_closed.py --subject_id ' + subject_id + ' --root_path ' + root_path + ' --margin ' + str(args.margin),
    'eyelid fit', osp.join(cur_path, '..', 'main'), osp.join(closed_path, 'eyelid_closed.json'))

print('closed anchor ready: ' + closed_path)
