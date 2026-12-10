"""Generate a closed-eye version of the captured face patch with LivePortrait's eye retargeting.

The point is an anchor pair that differs ONLY in the eyelid: same subject, same crop, same camera,
same SMFLIX parameters. So the source is never re-cropped (flag_do_crop=False); LivePortrait only
resizes it, which leaves the field of view, and therefore the camera, untouched.

Writes a sibling of face_patches that mirrors its layout, so run_sapiens_kpt.py and friends work on it
unchanged:
    captured/face_patches_closed/images/<frame>.png        closed eye, eye-open ratio --ratio
    captured/face_patches_closed/images_recon/<frame>.png   same pipeline with NO eye delta
    captured/face_patches_closed/bbox/<frame>.json          copied, the crop is the same one
    captured/face_patches_closed/eye_ratio.json             provenance + the reconstruction error
    captured/face_patches_closed/eye_sweep.png              with --sweep, a strip for eyeballing the range

images_recon is the control: it is what the decoder returns for an untouched source, so the
difference between it and the original patch is the generative drift that is NOT the eyelid.
Read it before deciding whether the open anchor should stay the original patch or become
images_recon (matched statistics, at the cost of a little sharpness).

Run from preprocess/tools:
    python run_liveportrait_eye.py --root_path $ABS_SUBJECT_ROOT [--ratio 0.0] [--sweep]
"""
import os
import os.path as osp
import sys
import json
import argparse

import numpy as np
import cv2

CUR_PATH = osp.dirname(osp.abspath(__file__))
ROOT = osp.dirname(osp.dirname(CUR_PATH))
LP_PATH = osp.join(CUR_PATH, 'LivePortrait')
if not osp.isdir(LP_PATH):  # no link under preprocess/tools (install.py: links)
    LP_PATH = osp.join(ROOT, 'third_modules', 'LivePortrait')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--ratio', type=float, dest='ratio', default=0.0)  # target eye-OPEN ratio. 0 = shut
    parser.add_argument('--frame', type=int, dest='frame', default=0)
    parser.add_argument('--src_rel', type=str, dest='src_rel', default=osp.join('captured', 'face_patches', 'images'))
    parser.add_argument('--sweep', dest='sweep', action='store_true')  # also write a strip over several ratios
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    return args


# ---- LivePortrait ----
# GradioPipeline is the usual entry point for retargeting, but it imports gradio, which this env does
# not have. LivePortraitWrapper + Cropper are all the retargeting path actually needs.
def build():
    sys.path.insert(0, LP_PATH)
    os.chdir(LP_PATH)  # the model paths in the configs are relative to the repo root
    from src.config.argument_config import ArgumentConfig
    from src.config.crop_config import CropConfig
    from src.config.inference_config import InferenceConfig
    from src.live_portrait_wrapper import LivePortraitWrapper
    from src.utils.cropper import Cropper

    partial_fields = lambda cls, kw: cls(**{k: v for k, v in kw.items() if hasattr(cls, k)})
    lp_args = ArgumentConfig()
    wrapper = LivePortraitWrapper(inference_cfg=partial_fields(InferenceConfig, lp_args.__dict__))
    cropper = Cropper(crop_cfg=partial_fields(CropConfig, lp_args.__dict__))
    return wrapper, cropper


def prepare(wrapper, cropper, src_path):
    """The flag_do_crop=False branch of GradioPipeline.prepare_retargeting_image: resize only, never crop,
    so the output keeps the source field of view and therefore the camera."""
    from src.utils.io import load_img_online
    from src.utils.camera import get_rotation_matrix
    img_rgb = load_img_online(src_path, mode='rgb', max_dim=1280, n=2)
    I_s = wrapper.prepare_source(img_rgb)
    lmk = cropper.calc_lmk_from_cropped_image(img_rgb)
    x_s_info = wrapper.get_kp_info(I_s)
    R_s = get_rotation_matrix(x_s_info['pitch'], x_s_info['yaw'], x_s_info['roll'])
    return wrapper.extract_feature_3d(I_s), wrapper.transform_keypoint(x_s_info), R_s, x_s_info, lmk


def retarget(wrapper, state, ratio, out_hw):
    """One decode. ratio None -> no eye delta at all (the reconstruction control)."""
    import torch
    f_s, x_s, R_s, x_s_info, lmk = state
    with torch.no_grad():
        x_d = x_s_info['scale'] * (x_s_info['kp'] @ R_s + x_s_info['exp']) + x_s_info['t']
        if ratio is not None:
            combined = wrapper.calc_combined_eye_ratio([[float(ratio)]], lmk)
            x_d = x_d + wrapper.retarget_eye(x_s, combined)
        x_d = wrapper.stitching(x_s, x_d)
        out = wrapper.parse_output(wrapper.warp_decode(f_s, x_s, x_d)['out'])[0]
    return cv2.resize(out, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_AREA)


# ---- main ----
def main():
    args = parse_args()
    src_dir = osp.join(args.root_path, args.src_rel)
    src_path = osp.join(src_dir, '%d.png' % args.frame)
    assert osp.isfile(src_path), 'no source face patch at ' + src_path
    out_dir = osp.dirname(src_dir) + '_closed'
    src_bgr = cv2.imread(src_path)
    H, W = src_bgr.shape[:2]
    print('source %s (%dx%d)' % (src_path, W, H))

    wrapper, cropper = build()
    from src.utils.retargeting_utils import calc_eye_close_ratio

    state = prepare(wrapper, cropper, src_path)
    lmk = state[4]
    assert lmk is not None, 'LivePortrait found no landmarks in the face patch; try a wider source crop'
    src_ratio = float(calc_eye_close_ratio(lmk[None]).mean())
    print('source eye-open ratio %.3f -> target %.3f' % (src_ratio, args.ratio))

    closed = retarget(wrapper, state, args.ratio, (H, W))
    recon = retarget(wrapper, state, None, (H, W))

    # how much of the change is the decoder rather than the eyelid?
    src_rgb = src_bgr[:, :, ::-1].astype(np.float32) / 255.
    d_recon = float(np.abs(recon.astype(np.float32) / 255. - src_rgb).mean())
    d_closed = float(np.abs(closed.astype(np.float32) / 255. - recon.astype(np.float32) / 255.).mean())
    print('mean |recon - source|  %.4f   (generative drift, should be small)' % d_recon)
    print('mean |closed - recon|  %.4f   (the eyelid edit itself)' % d_closed)

    for name, img in (('images', closed), ('images_recon', recon)):
        d = osp.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(osp.join(d, '%d.png' % args.frame), img[:, :, ::-1])
        print('wrote ' + osp.join(d, '%d.png' % args.frame))
    bbox_src = osp.join(osp.dirname(src_dir), 'bbox', '%d.json' % args.frame)  # same crop, copy so the dir stands alone
    if osp.isfile(bbox_src):
        os.makedirs(osp.join(out_dir, 'bbox'), exist_ok=True)
        with open(bbox_src) as f_in, open(osp.join(out_dir, 'bbox', '%d.json' % args.frame), 'w') as f_out:
            f_out.write(f_in.read())
    with open(osp.join(out_dir, 'eye_ratio.json'), 'w') as f:
        json.dump({'frame': args.frame, 'source_eye_ratio': src_ratio, 'closed_eye_ratio': args.ratio,
                   'drift_recon_vs_source': d_recon, 'diff_closed_vs_recon': d_closed,
                   'source': osp.relpath(src_path, args.root_path).replace('\\', '/')}, f, indent=1)

    if args.sweep:
        ratios = [0.0, 0.1, 0.2, 0.3, 0.4, round(src_ratio, 2)]
        tiles = [src_bgr[:, :, ::-1]] + [retarget(wrapper, state, r, (H, W)) for r in ratios]
        labels = ['source'] + ['%.2f' % r for r in ratios]
        sheet = np.concatenate(tiles, 1).copy()
        for i, t in enumerate(labels):
            cv2.putText(sheet, t, (i * W + 5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        cv2.imwrite(osp.join(out_dir, 'eye_sweep.png'), sheet[:, :, ::-1])
        print('wrote ' + osp.join(out_dir, 'eye_sweep.png') + '  (' + ' | '.join(labels) + ')')


if __name__ == '__main__':
    main()
