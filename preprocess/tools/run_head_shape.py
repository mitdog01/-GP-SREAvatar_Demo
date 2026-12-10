import os
import shutil
import os.path as osp
import sys
import argparse
import cv2

# estimate the identity head shape from a LivePortrait video that animates the captured face
# crop through many head angles, then overwrite captured/smplx_optimized/betas_head.json with it. the stages
# mirror run_generated_face.py, minus the ones only the avatar needs: preprocess/data/dataset.py reads
# cam_params, keypoints_whole_body, depths and smplx_init, so normals and part segmentation are skipped.

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--split', type=str, dest='split', default='captured') # the captured split the identity is read from and written to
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
        print('something bad happened when running ' + stage + ' (run_head_shape.py). terminate the script.')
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
id_split = args.split
SPLIT_NAME = osp.join(id_split, 'head_shape')
split_root_path = osp.join(root_path, SPLIT_NAME)
os.makedirs(split_root_path, exist_ok=True)

# crop face
crop_path = osp.join(root_path, id_split, 'face_crops', 'images', '0.png')
run('python crop_face.py --root_path ' + osp.join(root_path, id_split),
    'crop face', prepare_path, crop_path)

# SUPIR (super-resolve the face crop)
source_path = osp.join(root_path, id_split, 'face_crops', 'images_sr', '0_0.png')
run('python test_nodown.py --img_dir ' + osp.join(root_path, id_split, 'face_crops', 'images') +
    ' --save_dir ' + osp.join(root_path, id_split, 'face_crops', 'images_sr') + ' --upscale 1 --min_size 512 --SUPIR_sign F --no_llava', # saved at 512x512 (test.py resized back to the crop size)
    'SUPIR', osp.join(cur_path, 'SUPIR'), source_path)
sr_img = cv2.imread(source_path)
if max(sr_img.shape[:2]) > 512: # SUPIR ran above 512 (the crop's size rounded to 64): saved at 512x512
    cv2.imwrite(source_path, cv2.resize(sr_img, (512, 512), interpolation=cv2.INTER_AREA))

# LivePortrait. the source is already cropped to the face, so let it skip its own cropping. the driving
# video turns the head through the angles the head shape has to be resolved from
driving_path = osp.join(prepare_path, 'head_motion', 'driving.mp4')
video_path = osp.join(split_root_path, 'video.mp4')
run('python inference.py -s ' + source_path + ' -d ' + driving_path + ' -o ' + split_root_path +
    ' --no-flag-do-crop',
    'LivePortrait', osp.join(cur_path, 'LivePortrait'), video_path)

# LivePortrait names the output after its inputs
out_name = osp.splitext(osp.basename(source_path))[0] + '--' + osp.splitext(osp.basename(driving_path))[0] + '.mp4'
if not osp.isfile(video_path):
    shutil.move(osp.join(split_root_path, out_name), video_path)

sapiens_path = osp.join(cur_path, 'sapiens/lite/scripts/demo/torchscript')
run('python extract_frames.py --root_path ' + split_root_path,
    'extract frames', prepare_path, osp.join(split_root_path, 'images', '0.png'))

# SMFLIX (get initial SMPLX parameters)
run('python run_smflix.py --root_path ' + split_root_path,
    'SMFLIX', cur_path, osp.join(split_root_path, 'smplx_init', '0.json')) # run_smflix.py enters SMFLIX by itself

# the crop box and the captured camera define this split's camera exactly, so overwrite SMFLIX's
# estimate of it. no skip guard: it only rewrites cam_params and takes no time
run('python set_crop_camera.py --root_path ' + split_root_path + ' --captured_path ' + osp.join(root_path, id_split),
    'crop camera', prepare_path, 'never skip')

# sapiens (keypoints)
run('python run_sapiens_kpt.py --root_path ' + split_root_path + ' --vis_format video',
    'sapiens pose', sapiens_path, osp.join(split_root_path, 'keypoints_whole_body', '0.json'))

# segment-anything (binary mask using keypoints from sapiens)
run('python run_sam.py --root_path ' + split_root_path + ' --vis_format video',
    'segment-anything', osp.join(cur_path, 'segment-anything'), osp.join(split_root_path, 'masks', '0.png'))

# sapiens (depth using binary masks from segment-anything)
run('python run_sapiens_depth.py --root_path ' + split_root_path + ' --vis_format video',
    'sapiens depth', sapiens_path, osp.join(split_root_path, 'depths', '0.npy'))

# fit one betas_head shared by every frame
result_path = osp.join(cur_path, '..', 'output', 'result', subject_id, 'smplx_optimized')
run('python fit_head_shape.py --subject_id ' + subject_id + ' --split ' + SPLIT_NAME,
    'head shape fitting', osp.join(cur_path, '..', 'main'), osp.join(split_root_path, 'smplx_optimized', 'betas_head.json'))
if not osp.isdir(osp.join(split_root_path, 'smplx_optimized')):
    shutil.move(result_path, split_root_path)

# hand the head shape and the rebuilt captured mesh over to 'captured', where everything downstream reads
# the identity from
id_root_path = osp.join(root_path, id_split, 'smplx_optimized')
shutil.copyfile(osp.join(split_root_path, 'smplx_optimized', 'betas_head.json'), osp.join(id_root_path, 'betas_head.json'))
shutil.copyfile(osp.join(split_root_path, 'smplx_optimized', 'captured_mesh.ply'), osp.join(id_root_path, 'meshes', '0.ply'))
print('head shape written to ' + osp.join(id_root_path, 'betas_head.json'))
