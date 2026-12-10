import os
import shutil
from fs_utils import link_dir
import os.path as osp
import sys
import argparse
import cv2
from glob import glob

# per driving motion: the split it lands in, the frames generated (the driving video is resampled to this
# many evenly spaced frames; None uses the whole video; --frame_num overrides every entry) and the options
# passed to fit_wo_id_opt.py. every face_motion_* needs an entry.
# neutral head stage (train_head): generated_face_0 (head turns). blinks come from the closed-eye captured anchor
# (run_closed_anchor.py), so there is no blink or expression split any more.
# generated_face_0 also receives the HyPlaneHead orbit frames (yaw 90..270) from run_hyplane.py, see ORBIT_SPLIT
MOTIONS = { # motion: (split, frame_num, fit options)
    'face_motion_0': ('generated_face_0', 125, '--fix_expr'), # neutral head turns: 612-frame driving video resampled to 125, one shared expression
}

# the split that gets the HyPlaneHead orbit frames (side / back views of the head) appended once its own frames
# are fitted: run_hyplane.py stages them under <split>/hyplane and merges them last
ORBIT_SPLIT = 'generated_face_0'

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--frame_num', type=int, dest='frame_num') # default: FRAME_NUM per motion
    parser.add_argument('--face_motion_name', type=str, dest='face_motion_name') # default: every face_motion_*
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
        print('something bad happened when running ' + stage + ' (run_generated_face.py). terminate the script.')
        sys.exit(1)
    os.chdir(cur_path)

# get path
args = parse_args()
root_path = args.root_path
cur_path = osp.dirname(osp.abspath(__file__))
if root_path[-1] == '/':
    subject_id = osp.basename(osp.dirname(root_path))
else:
    subject_id = osp.basename(root_path)
prepare_path = osp.join(cur_path, 'prepare_training_video_generation')

# fit_wo_id_opt.py, vis.py and unwrap.py read the subject through data/subjects, like the other drivers
os.makedirs(osp.join(cur_path, '..', 'data', 'subjects'), exist_ok=True)
if not osp.isdir(osp.join(cur_path, '..', 'data', 'subjects', subject_id)):
    link_dir(root_path, osp.join(cur_path, '..', 'data', 'subjects', subject_id))

# crop face
crop_path = osp.join(root_path, 'captured', 'face_crops', 'images', '0.png')
run('python crop_face.py --root_path ' + osp.join(root_path, 'captured'),
    'crop face', prepare_path, crop_path)

# SUPIR (super-resolve the face crop). test_nodown.py keeps the diffusion resolution instead of shrinking
# back to the crop size, and min_size 512 makes that resolution 512x512: LivePortrait resizes the source to
# 256 itself, so this replaces the upsample-from-native-crop it would do otherwise. run_head_shape.py makes
# the same call, so whichever runs first makes the source both use
crop_sr_path = osp.join(root_path, 'captured', 'face_crops', 'images_sr', '0_0.png')
run('python test_nodown.py --img_dir ' + osp.join(root_path, 'captured', 'face_crops', 'images') +
    ' --save_dir ' + osp.join(root_path, 'captured', 'face_crops', 'images_sr') +
    ' --upscale 1 --min_size 512 --SUPIR_sign F --no_llava',
    'SUPIR', osp.join(cur_path, 'SUPIR'), crop_sr_path)
sr_img = cv2.imread(crop_sr_path)
if max(sr_img.shape[:2]) > 512: # the crop size rounds up to a multiple of 64, so the diffusion can land above 512
    cv2.imwrite(crop_sr_path, cv2.resize(sr_img, (512, 512), interpolation=cv2.INTER_AREA))

# jobs: (split, driving motion, source image). one split per face_motion_* (each holds one driving.mp4) with
# the restored captured crop as the source. --face_motion_name runs that motion's own
# split only
face_motion_names = sorted([osp.basename(x) for x in glob(osp.join(prepare_path, 'face_motion_*'))])
if args.face_motion_name is not None:
    assert args.face_motion_name in face_motion_names, args.face_motion_name + ' is not in ' + prepare_path
    face_motion_names = [args.face_motion_name]
assert all(x in MOTIONS for x in face_motion_names), 'add every face_motion_* to MOTIONS: ' + str(face_motion_names)
jobs = [(MOTIONS[x][0], x, crop_sr_path) for x in face_motion_names]
for split_name, face_motion_name, source_path in jobs:

    assert osp.isfile(source_path), 'source ' + source_path + ' is missing. run the split it comes from first'
    _, motion_frame_num, fit_opts = MOTIONS[face_motion_name]
    split_root_path = osp.join(root_path, split_name)
    os.makedirs(split_root_path, exist_ok=True)
    driving_path = osp.join(prepare_path, face_motion_name, 'driving.mp4')

    # LivePortrait animates one frame per driving frame, so thin out the driving video to set how
    # many frames get generated
    frame_num = args.frame_num if args.frame_num is not None else motion_frame_num
    if frame_num is not None:
        sampled_path = osp.join(split_root_path, 'driving.mp4')
        run('python sample_driving.py --driving_path ' + driving_path + ' --save_path ' + sampled_path +
            ' --frame_num ' + str(frame_num),
            'sample driving', prepare_path, sampled_path)
        driving_path = sampled_path

    # LivePortrait. the source is already cropped to the face, so let it skip its own cropping
    video_path = osp.join(split_root_path, 'video.mp4')
    run('python inference.py -s ' + source_path + ' -d ' + driving_path + ' -o ' + split_root_path +
        ' --no-flag-do-crop',
        'LivePortrait', osp.join(cur_path, 'LivePortrait'), video_path)

    # LivePortrait names the output after its inputs
    out_name = osp.splitext(osp.basename(source_path))[0] + '--' + osp.splitext(osp.basename(driving_path))[0] + '.mp4'
    if not osp.isfile(video_path):
        shutil.move(osp.join(split_root_path, out_name), video_path)

    # from here on the generated video is treated like captured footage, so the stages mirror
    # run_captured.py (minus the 'captured'-only ones: Intrinsic, ResShift, face patch keypoints)
    sapiens_path = osp.join(cur_path, 'sapiens/lite/scripts/demo/torchscript')
    run('python extract_frames.py --root_path ' + split_root_path,
        'extract frames', prepare_path, osp.join(split_root_path, 'images', '0.png'))

    # SMFLIX (get initial SMPLX parameters and head shape parameter)
    run('python run_smflix.py --root_path ' + split_root_path,
        'SMFLIX', cur_path, osp.join(split_root_path, 'smplx_init', '0.json')) # run_smflix.py enters SMFLIX by itself

    # the crop box and the captured camera define this split's camera exactly, so overwrite SMFLIX's
    # estimate of it. no skip guard: it only rewrites cam_params and takes no time
    run('python set_crop_camera.py --root_path ' + split_root_path,
        'crop camera', prepare_path, 'never skip')

    # sapiens (keypoints)
    run('python run_sapiens_kpt.py --root_path ' + split_root_path + ' --vis_format video',
        'sapiens pose', sapiens_path, osp.join(split_root_path, 'keypoints_whole_body', '0.json'))

    # RobustVideoMatting (binary mask from video matting. recurrent over frames, so unlike SAM it needs
    # no keypoints and keeps the hair boundary stable across the video)
    run('python run_rvm.py --root_path ' + split_root_path,
        'RobustVideoMatting', osp.join(cur_path, 'RobustVideoMatting'), osp.join(split_root_path, 'masks', '0.png'))

    # sapiens (depth, normal and part segmentation using binary masks from RobustVideoMatting)
    run('python run_sapiens_depth.py --root_path ' + split_root_path + ' --vis_format video',
        'sapiens depth', sapiens_path, osp.join(split_root_path, 'depths', '0.npy'))
    run('python run_sapiens_normal.py --root_path ' + split_root_path + ' --vis_format video',
        'sapiens normal', sapiens_path, osp.join(split_root_path, 'normals', '0.npy'))
    run('python run_sapiens_seg.py --root_path ' + split_root_path + ' --vis_format video',
        'sapiens segmentation', sapiens_path, osp.join(split_root_path, 'segs', '0.png'))

    # RealDenseFace (3D face targets the face fitting supervises the expression with)
    run('python run_realdenseface.py --root_path ' + split_root_path,
        'RealDenseFace', cur_path, osp.join(split_root_path, 'face3d_gt.npz'))

    # fit SMPLX to the face crop. everything the crop cannot see (the root, the body below the neck and
    # the hands) is pinned to the captured fit, so only the head is optimized
    smplx_param_path = osp.join(split_root_path, 'smplx_optimized', 'smplx_params', '0.json')
    if not osp.isfile(smplx_param_path):
        run('python fit_wo_id_opt.py --subject_id ' + subject_id + ' --split ' + split_name + ' --face_only ' + fit_opts,
            'face fitting', osp.join(cur_path, '..', 'main'), smplx_param_path)
        shutil.move(osp.join(cur_path, '..', 'output', 'result', subject_id, 'smplx_optimized'), split_root_path)

    # render the fitted mesh for sanity check
    run('python vis.py --root_path ' + split_root_path,
        'visualizing fitting', prepare_path, osp.join(split_root_path, 'smplx_optimized', 'renders', '0.jpg'))

    # frames that made it all the way through, for avatar/data/dataset.py
    frame_idx_list_path = osp.join(split_root_path, 'frame_idx_list.txt')
    if not osp.isfile(frame_idx_list_path):
        frame_idx_list = sorted([int(osp.basename(x)[:-5]) for x in glob(osp.join(split_root_path, 'smplx_optimized', 'smplx_params', '*.json'))])
        with open(frame_idx_list_path, 'w') as f:
            f.write('\n'.join([str(x) for x in frame_idx_list]))

    # HyPlaneHead orbit frames for the neutral-head split (PTI once per subject, then yaw 90..270 renders, RVM,
    # Sapiens, cameras, merge; every stage inside skips on its own outputs)
    if split_name == ORBIT_SPLIT:
        run('python run_hyplane.py --root_path ' + root_path,
            'HyPlaneHead orbit', cur_path, osp.join(split_root_path, 'hyplane', '.merged'))
