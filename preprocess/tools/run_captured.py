import os
import os.path as osp
import sys
import argparse
import json
import shutil
from glob import glob
import cv2
from fs_utils import link_dir
from upsize_crops import next_size # long side below 512 -> 512, otherwise -> 1024

# one driver for both real splits of a subject: 'captured' (the original image) and 'captured_sr' (its SUPIR at long side
# 1024/1536)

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
        print('something bad happened when running ' + stage + ' (run_captured.py). terminate the script.')
        sys.exit(1) # bare sys.exit() would report success
    os.chdir(cur_path)

# get path
args = parse_args()
subject_root = args.root_path.rstrip('/')
subject_id = osp.basename(subject_root)
cur_path = osp.dirname(osp.abspath(__file__))
sapiens_path = osp.join(cur_path, 'sapiens/lite/scripts/demo/torchscript')
main_path = osp.join(cur_path, '..', 'main')

def process_split(split):
    """[1]-[9] of one split (SMFLIX .. face patch keypoints), then [10] the fit: SMPLX params + identity offsets, head shape, vis, unwrap."""
    root_path = osp.join(subject_root, split)

    ## ----------------------------------------------------------------------
    # [1/10] SMFLIX (get initial SMPLX parameters and head shape parameter)
    run('python run_smflix.py --root_path ' + root_path, # run_smflix.py enters SMFLIX by itself
        'SMFLIX', cur_path, osp.join(root_path, 'smflix_init', 'shape.json'))

    ## ----------------------------------------------------------------------
    # [2/10] sapiens (keypoints)
    run('python run_sapiens_kpt.py --root_path ' + root_path + ' --vis_format image',
        'sapiens pose', sapiens_path, osp.join(root_path, 'keypoints_whole_body', '0.json'))

    ## ----------------------------------------------------------------------
    # [3/10] segment-anything (binary mask using keypoints from sapiens)
    run('python run_sam.py --root_path ' + root_path + ' --vis_format image',
        'segment-anything', osp.join(cur_path, 'segment-anything'), osp.join(root_path, 'masks', '0.png'))

    ## ----------------------------------------------------------------------
    # [4/10] sapiens (depth using binary masks from Segment Anything)
    run('python run_sapiens_depth.py --root_path ' + root_path + ' --vis_format image',
        'sapiens depth', sapiens_path, osp.join(root_path, 'depths', '0.npy'))

    ## ----------------------------------------------------------------------
    # [5/10] sapiens (normal using binary masks from Segment Anything)
    run('python run_sapiens_normal.py --root_path ' + root_path + ' --vis_format image',
        'sapiens normal', sapiens_path, osp.join(root_path, 'normals', '0.npy'))

    ## ----------------------------------------------------------------------
    # [6/10] sapiens (part segmentation using binary masks from Segment Anything)
    run('python run_sapiens_seg.py --root_path ' + root_path + ' --vis_format image',
        'sapiens segmentation', sapiens_path, osp.join(root_path, 'segs', '0.png'))

    ## ----------------------------------------------------------------------
    # [7/10] Intrinsic (albedo)
    run('python run_intrinsic.py --root_path ' + root_path,
        'Intrinsic', osp.join(cur_path, 'Intrinsic'), osp.join(root_path, 'image_intrinsics', '0_albedo.png'))

    ## ----------------------------------------------------------------------
    # [8/10] SUPIR (face patch super-resolution)
    run('python run_supir.py --root_path ' + root_path,
        'SUPIR', osp.join(cur_path, 'SUPIR'), osp.join(root_path, 'face_patches', 'images', '0.png'))

    ## ----------------------------------------------------------------------
    # [9/10] sapiens (face patch keypoints)
    run('python run_sapiens_kpt.py --root_path ' + osp.join(root_path, 'face_patches') + ' --vis_format image',
        'sapiens face pose', sapiens_path, osp.join(root_path, 'face_patches', 'keypoints_whole_body', '0.json'))

    ## ----------------------------------------------------------------------
    # [10/10] fit SMPLX to the split's image, render mesh, and unwrap texture
    os.makedirs(osp.join(cur_path, '..', 'data', 'subjects'), exist_ok=True)
    if not osp.isdir(osp.join(cur_path, '..', 'data', 'subjects', subject_id)):
        link_dir(subject_root, osp.join(cur_path, '..', 'data', 'subjects', subject_id)) # the subject root: fit_w_id_opt.py reads data/subjects/<id>/<split>
    # [10-a] optimization: SMPLX params + identity offsets (shape/face/joint)
    # [10-b] move optimization results into the subject directory. both are keyed on the moved result: the fit
    # only lands in output/result until the mv, and a second mv would nest the old directory
    fit_path = osp.join(root_path, 'smplx_optimized', 'shape_param.json')
    # a stale result of an earlier (interrupted) fit must never be moved in with this one
    if not osp.isfile(fit_path):
        shutil.rmtree(osp.join(cur_path, '..', 'output', 'result', subject_id, 'smplx_optimized'), ignore_errors=True)
    run('python fit_w_id_opt.py --subject_id ' + subject_id + ' --split ' + split,
        'fitting', main_path, fit_path)
    if not osp.isfile(fit_path):
        shutil.move(osp.join(cur_path, '..', 'output', 'result', subject_id, 'smplx_optimized'), root_path)
    # [10-c] refit the identity head shape from a head-turn video of the split's face crop, and overwrite
    # <split>/smplx_optimized/{betas_head.json, meshes/0.ply}. runs before vis/unwrap so both see the final
    # head shape. never skipped here: it skips its own stages and always re-copies the result over the fit
    run('python run_head_shape.py --root_path ' + subject_root + ' --split ' + split,
        'fitting the head shape', cur_path, 'never skip')
    # [10-d] render the fitted mesh for sanity check
    run('python vis.py --subject_id ' + subject_id + ' --split ' + split,
        'visualizing fitting', main_path, osp.join(root_path, 'smplx_optimized', 'renders', '0.jpg'))
    # [10-e] unwrap image/seg onto the SMPLX UV map (texture PNGs). --min_cos 0.5: texels of faces seen at more than 60 deg
    # from the camera (cheek sides, silhouette) are left out, the inpainting fills them
    run('python unwrap.py --subject_id ' + subject_id + ' --split ' + split + ' --min_cos 0.5',
        'unwrapping texture', main_path, osp.join(root_path, 'smplx_optimized', 'smplx_texture_inpaint.png'))

## ======================================================================
# A. the captured split (the original image)
captured_path = osp.join(subject_root, 'captured')
captured_sr_path = osp.join(subject_root, 'captured_sr')
print('===== captured =====')

# [A0] crop the person out of the subject's original image (any png at the top of the subject directory) into
# captured/images/0.png, the NeuMan/X-Humans eval crop
img_orig = sorted(glob(osp.join(subject_root, '*.png')))
if img_orig:
    run('python crop_captured.py ' + img_orig[0],
        'cropping the captured image', cur_path, osp.join(captured_path, 'images', '0.png'))

process_split('captured')

## ----------------------------------------------------------------------
# [A10.5] closed-eye anchor for train_head: LivePortrait shuts the eyes of the SUPIR face patch, the SMFLIX eyelid value
# comes from the lid contact point. writes captured/face_patches_closed/
run('python run_closed_anchor.py --root_path ' + subject_root,
    'closed-eye anchor', cur_path, osp.join(captured_path, 'face_patches_closed', 'eyelid_closed.json'))

## ----------------------------------------------------------------------
# [A11] SUPIR (the whole image into captured/images_sr at long side 1024 for originals up to 1024, 1536 for larger ones; images/
# is left untouched, so the captured split still reads the original). min_size 0: no internal upscale, and test.py saves at the
# input size. this one SR is both the animation source (run_generated_scail.py --img_dir images_sr) and the captured_sr image
sr_input_path = osp.join(captured_path, 'images_sr_input')
if not osp.isfile(osp.join(captured_path, 'images_sr', '0.png')):
    img = cv2.imread(osp.join(captured_path, 'images', '0.png'))
    scale = (1024 if max(img.shape[:2]) <= 1024 else 1536) / max(img.shape[:2])
    os.makedirs(sr_input_path, exist_ok=True)
    cv2.imwrite(osp.join(sr_input_path, '0.png'), cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA))
run('python test.py --img_dir ' + sr_input_path + ' --save_dir ' + osp.join(captured_path, 'images_sr') + ' --upscale 1 --min_size 0 --SUPIR_sign F --no_llava',
    'SUPIR image', osp.join(cur_path, 'SUPIR'), osp.join(captured_path, 'images_sr', '0.png'))
shutil.rmtree(sr_input_path, ignore_errors=True)
if osp.isfile(osp.join(captured_path, 'images_sr', '0_0.png')): # SUPIR names its output '$FRAME_IDX_$SAMPLE_IDX.png'
    shutil.move(osp.join(captured_path, 'images_sr', '0_0.png'), osp.join(captured_path, 'images_sr', '0.png'))
# the captured_sr split: its image is this SR, and images_orig the original (kept outside images/: smflix/sam glob images/*.png)
for name, src in (('images', osp.join(captured_path, 'images_sr', '0.png')), ('images_orig', osp.join(captured_path, 'images', '0.png'))):
    if not osp.isfile(osp.join(captured_sr_path, name, '0.png')):
        os.makedirs(osp.join(captured_sr_path, name), exist_ok=True)
        shutil.copy2(src, osp.join(captured_sr_path, name, '0.png'))

## ======================================================================
# B. the captured_sr split (the SR image; same stages, its own fit)
print('===== captured_sr =====')
process_split('captured_sr')

## ======================================================================
# C. part crops (crop_seg_parts.py into captured/parts_crop, boxes in parts_crop/bbox), each enlarged to long side 512/1024
# (upsize_crops.next_size, as crop_test), then SUPIR of every crop but the _vis overview at that size (min_size 0: no internal
# upscale) into captured_sr/parts_crop_sr/<part>/images/<frame>.png, halved to long side 512 where SUPIR ran at 1024, with the box
# scaled to the captured_sr image in <part>/bbox/<frame>.json: the body patch layout avatar/data/dataset.py reads
print('===== part crops =====')
run('python crop_seg_parts.py --root_path ' + captured_path,
    'part crops', cur_path, osp.join(captured_path, 'parts_crop', '0_vis.png')) # the overview is written last, whatever parts the frame has
parts_sr_path = osp.join(captured_sr_path, 'parts_crop_sr')
stage_path = osp.join(parts_sr_path, 'input_todo') # SUPIR reads a whole directory, so hand it only the crops still missing

def layout_parts_sr():
    # SUPIR writes '<frame>_<part>_0.png' flat into parts_sr_path: move each into <part>/images/<frame>.png
    for x in glob(osp.join(parts_sr_path, '*_0.png')):
        frame_idx, part = osp.basename(x)[:-len('_0.png')].split('_', 1)
        os.makedirs(osp.join(parts_sr_path, part, 'images'), exist_ok=True)
        shutil.move(x, osp.join(parts_sr_path, part, 'images', frame_idx + '.png'))

layout_parts_sr() # results of an earlier run that stopped before the move
os.makedirs(stage_path, exist_ok=True)
for x in glob(osp.join(captured_path, 'parts_crop', '*.png')):
    if x.endswith('_vis.png'):
        continue
    frame_idx, part = osp.basename(x)[:-4].split('_', 1)
    if osp.isfile(osp.join(parts_sr_path, part, 'images', frame_idx + '.png')):
        continue
    crop = cv2.imread(x)
    scale = next_size(max(crop.shape[:2])) / max(crop.shape[:2])
    crop = cv2.resize(crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(osp.join(stage_path, osp.basename(x)), crop)
print('part crops: %d to super-resolve' % len(os.listdir(stage_path)))
if len(os.listdir(stage_path)) > 0:
    run('python test_nodown.py --img_dir ' + stage_path + ' --save_dir ' + parts_sr_path + ' --upscale 1 --min_size 0 --SUPIR_sign F --no_llava',
        'SUPIR part crops', osp.join(cur_path, 'SUPIR'), 'never skip')
    layout_parts_sr()
shutil.rmtree(stage_path, ignore_errors=True)
# the crops SUPIR ran at long side 1024 are halved to 512 (INTER_AREA), so every part patch trains at long side 512: the VRAM of
# the face-style part losses grows with the pixels (avatarrex_lbn2 at 1024: 4.1 Mpx, spilled). the bbox is in image coordinates
# and stays. runs on every pass, a crop at 512 or below is left alone
PARTS_SR_MAX_SIZE = 512
for x in glob(osp.join(parts_sr_path, '*', 'images', '*.png')):
    patch_sr = cv2.imread(x)
    if max(patch_sr.shape[:2]) > PARTS_SR_MAX_SIZE:
        scale = PARTS_SR_MAX_SIZE / max(patch_sr.shape[:2])
        cv2.imwrite(x, cv2.resize(patch_sr, (round(patch_sr.shape[1] * scale), round(patch_sr.shape[0] * scale)), interpolation=cv2.INTER_AREA))
# bbox: the crop's box in the captured image, scaled to the captured_sr image whose cam_params the avatar trains with. runs on
# every pass, so the boxes follow captured_sr/images even after it is regenerated.
# the captured split gets the same layout under captured/parts_crop/<part> (what dataset.py reads for captured, cfg.parts_patch_dir)
# with the raw crop and the box as is, so --real_split captured trains with the original part patches
for x in glob(osp.join(captured_path, 'parts_crop', 'bbox', '*.json')):
    frame_idx, part = osp.basename(x)[:-5].split('_', 1)
    h, w = cv2.imread(osp.join(captured_path, 'images', frame_idx + '.png')).shape[:2]
    h_sr, w_sr = cv2.imread(osp.join(captured_sr_path, 'images', frame_idx + '.png')).shape[:2]
    with open(x) as f:
        bx, by, bw, bh = json.load(f)
    os.makedirs(osp.join(parts_sr_path, part, 'bbox'), exist_ok=True)
    with open(osp.join(parts_sr_path, part, 'bbox', frame_idx + '.json'), 'w') as f:
        json.dump([bx * w_sr / w, by * h_sr / h, bw * w_sr / w, bh * h_sr / h], f) # xywh
    for name in ('images', 'bbox'):
        os.makedirs(osp.join(captured_path, 'parts_crop', part, name), exist_ok=True)
    shutil.copy2(osp.join(captured_path, 'parts_crop', frame_idx + '_' + part + '.png'), osp.join(captured_path, 'parts_crop', part, 'images', frame_idx + '.png'))
    shutil.copy2(x, osp.join(captured_path, 'parts_crop', part, 'bbox', frame_idx + '.json'))
print('done: ' + subject_root)