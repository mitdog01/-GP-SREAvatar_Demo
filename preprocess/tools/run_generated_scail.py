import os
import os.path as osp
from glob import glob
import sys
import shutil
from fs_utils import link_dir
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--motion_name', type=str, dest='motion_name') # default: every motion in MOTION_NAMES
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args

MOTION_NAMES = ['motion_7', 'motion_3']
COMFY_ROOT = os.environ.get('SCAIL2_COMFY_ROOT', osp.join(osp.dirname(osp.abspath(__file__)), '..', '..', 'third_modules', 'ComfyUI')) # SCAIL-2 runs in ComfyUI's python (install.py: comfyui)
COMFY_PYTHON = osp.join(COMFY_ROOT, 'python_embeded', 'python.exe') if os.name == 'nt' else osp.join(COMFY_ROOT, 'venv', 'bin', 'python')

def run(cmd, stage, work_path, out_path):
    """Run one stage from work_path, unless out_path is already there."""
    if osp.isfile(out_path):
        print('skip ' + stage + ': ' + out_path + ' is already there')
        return
    os.chdir(work_path)
    print(cmd)
    result = os.system(cmd)
    if (result != 0):
        print('something bad happened when running ' + stage + ' (run_generated.py). terminate the script.')
        sys.exit(1) # bare sys.exit() would report success
    os.chdir(cur_path)

# get path
args = parse_args()
root_path = args.root_path
cur_path = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, osp.join(cur_path, '..', 'main'))
sys.path.insert(0, osp.join(cur_path, '..', 'common'))
if root_path[-1] == '/':
    subject_id = osp.basename(osp.dirname(root_path))
else:
    subject_id = osp.basename(root_path)
prepare_path = osp.join(cur_path, 'prepare_training_video_generation')
sapiens_path = osp.join(cur_path, 'sapiens/lite/scripts/demo/torchscript')

# iterate each motion
motion_names = sorted([osp.basename(x) for x in glob(osp.join(prepare_path, 'motion_*'))])
motion_names = [x for x in motion_names if x in MOTION_NAMES]
if args.motion_name is not None:
    assert args.motion_name in motion_names, args.motion_name + ' is not in ' + prepare_path
    motion_names = [args.motion_name]
for motion_name in motion_names:

    motion_path = osp.join(prepare_path, motion_name).replace('\\', '/')
    if not osp.isdir(osp.join(motion_path, 'smplx_params')):
        run('python run_motion.py --root_path ' + motion_path,
            'motion asset', cur_path, 'never skip')
    # segment-anything on the driving frames: prepare_video.py whitens their background for SCAIL-2
    run('python run_sam.py --root_path ' + motion_path + ' --vis_format video',
        'segment-anything (motion)', osp.join(cur_path, 'segment-anything'), osp.join(motion_path, 'masks', '0.png'))

    split_name = motion_name.replace('motion', 'generated') # e.g., generated_3
    split_root_path = osp.join(root_path, split_name)
    os.makedirs(split_root_path, exist_ok=True)

    # SCAIL-2. video_to_scail.mp4 is the guard because it is the last output of prepare_video.py, which shares
    # smplx_optimized with fix_foot_pose.py below, so that directory cannot tell the two stages apart
    run('python prepare_video.py --root_path ' + split_root_path + ' --motion_path ' + motion_name + ' --img_dir images_sr', # hard-coded path to get motion. the image to animate is the SR of captured/images/0.png
        'SCAIL-2 input', prepare_path, osp.join(split_root_path, 'video_to_scail.mp4'))
    run('"' + COMFY_PYTHON + '" ' + osp.join(cur_path, 'scail2', 'run_scail2.py') +
        ' --image ' + osp.join(split_root_path, 'img_to_anim.png') + ' --video ' + osp.join(split_root_path, 'video_to_scail.mp4') +
        ' --out_dir ' + split_root_path,
        'SCAIL-2', cur_path, osp.join(split_root_path, 'images', '0.png'))
    # the frames avatar/data/dataset.py trains on: every frame prepare_video.py numbered (frame_idx_list_v2.txt,
    # copied from the motion). an existing list is a hand-picked subset and stays
    if not osp.isfile(osp.join(split_root_path, 'frame_idx_list.txt')):
        shutil.copy(osp.join(split_root_path, 'frame_idx_list_v2.txt'), osp.join(split_root_path, 'frame_idx_list.txt'))

    # sapiens (keypoints)
    run('python run_sapiens_kpt.py --root_path ' + split_root_path + ' --vis_format video',
        'sapiens pose', sapiens_path, osp.join(split_root_path, 'keypoints_whole_body', '0.json'))

    # segment-anything (binary mask using keypoints from SMPL-X)
    run('python run_sam.py --root_path ' + split_root_path + ' --vis_format video',
        'segment-anything', osp.join(cur_path, 'segment-anything'), osp.join(split_root_path, 'masks', '0.png'))

    # sapiens (depth, normal and part segmentation using binary masks from segment-anything)
    run('python run_sapiens_depth.py --root_path ' + split_root_path + ' --vis_format video',
        'sapiens depth', sapiens_path, osp.join(split_root_path, 'depths', '0.npy'))
    run('python run_sapiens_normal.py --root_path ' + split_root_path + ' --vis_format video',
        'sapiens normal', sapiens_path, osp.join(split_root_path, 'normals', '0.npy'))
    run('python run_sapiens_seg.py --root_path ' + split_root_path + ' --vis_format video',
        'sapiens segmentation', sapiens_path, osp.join(split_root_path, 'segs', '0.png'))

    # fit_wo_id_opt.py and unwrap.py read the subject through data/subjects
    os.makedirs(osp.join(cur_path, '..', 'data', 'subjects'), exist_ok=True)
    if not osp.isdir(osp.join(cur_path, '..', 'data', 'subjects', subject_id)):
        link_dir(root_path, osp.join(cur_path, '..', 'data', 'subjects', subject_id))

    # fix foot poses. keyed on the pose fit below, since fix_foot_pose.py overwrites what prepare_video.py
    # already wrote and fit_pose.py refits the ankles anyway
    run('python fix_foot_pose.py --root_path ' + split_root_path,
        'fixing foot poses', prepare_path, osp.join(split_root_path, 'smplx_optimized', 'fit_pose.json'))

    # refit every pose to the keypoints and depth maps of the generated video (SCAIL-2 does not follow the
    # driving motion closely), then render the result
    run('python fit_pose.py --root_path ' + split_root_path + ' --itr_opt_num 150', # depth loss and lr decay start at itr 100 (main/config.py)
        'fitting poses', prepare_path, osp.join(split_root_path, 'smplx_optimized', 'fit_pose.json'))
    run('python vis.py --root_path ' + split_root_path,
        'visualizing SCAIL-2', prepare_path, osp.join(split_root_path, 'smplx_optimized.mp4'))

    # unwrap texture
    run('python unwrap.py --subject_id ' + subject_id + ' --split ' + split_name,
        'unwrapping texture', osp.join(cur_path, '..', 'main'), osp.join(split_root_path, 'smplx_optimized', 'smplx_texture_inpaint.png'))
