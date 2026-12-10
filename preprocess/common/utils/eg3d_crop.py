"""EG3D/FFHQ face-crop and camera-label utilities for the HyPlaneHead PTI front-end (tools/run_hyplane_pti.py).

Vendored from FateAvatar tools/crop_utils/affine_util.py (via HeadEngine headengine/eg3d_crop_utils.py) and trimmed
to what PERSONA uses: the 68-landmark 'ffhq' quad, the plain and the final (reflected + blurred border) crops, the
3DDFA pose decomposition and the 25-d EG3D camera label. crop_affine / warp_like are added so a mask can be cut
with exactly the final crop's affine warp.
"""
import cv2
import numpy as np
from math import cos, atan2, asin


def eg3dcamparams(R_in):
    """25-d EG3D label (cam2world 4x4 + normalized 3x3 intrinsics) from a 4x4 world2cam rotation, camera at 2.7."""
    camera_dist = 2.7
    intrinsics = np.array([[4.2647, 0, 0.5], [0, 4.2647, 0.5], [0, 0, 1]])
    R = np.array(R_in).astype(np.float32).reshape(4, 4)
    t = np.eye(4, dtype=np.float32)
    t[2, 3] = -camera_dist
    convert = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]).astype(np.float32)  # to the OpenCV camera
    cam2world = np.linalg.inv(convert @ t @ R)
    return np.concatenate([cam2world.reshape(16), intrinsics.reshape(9)], -1)


def get_crop_bound(lm, method='ffhq'):
    """Crop quad (4x2), its center and half-axes from 68 iBUG landmarks."""
    assert len(lm) == 68, 'expected 68 iBUG landmarks, got %d' % len(lm)
    left_e = np.mean(lm[36:42], axis=0)
    right_e = np.mean(lm[42:48], axis=0)
    nose = lm[33]
    left_m = lm[48]
    right_m = lm[54]
    center = (lm[0] + lm[16]) * 0.5
    if method == 'ffhq':
        eye_to_eye = right_e - left_e
        eye_avg = (left_e + right_e) * 0.5
        mouth_avg = (left_m + right_m) * 0.5
        eye_to_mouth = mouth_avg - eye_avg
        x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
        x /= np.hypot(*x)
        x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
        y = np.flipud(x) * [-1, 1]
        c = eye_avg + eye_to_mouth * 0.1
    elif method == 'default':
        eye_to_eye = right_e - left_e
        eye_avg = (left_e + right_e) * 0.5
        eye_to_nose = nose - eye_avg
        x = eye_to_eye.copy()
        x /= np.hypot(*x)
        x *= max(np.hypot(*eye_to_eye) * 2.4, np.hypot(*eye_to_nose) * 2.75)
        y = np.flipud(x) * [-1, 1]
        c = center
    else:
        raise ValueError('%s crop method not supported' % method)
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    return quad.astype(np.float32), c, x, y


def crop_affine(quad, size=512, top_expand=0.1, left_expand=0.05, bottom_expand=0.0, right_expand=0.05):
    """The affine warp of crop_final: the quad -> a size x size square inside a slightly larger canvas."""
    crop_w = int(size * (1 + left_expand + right_expand))
    crop_h = int(size * (1 + top_expand + bottom_expand))
    top = int(size * top_expand)
    left = int(size * left_expand)
    size -= 1
    bound = np.array([[left, top], [left, top + size], [left + size, top + size], [left + size, top]], dtype=np.float32)
    return cv2.getAffineTransform(quad[:3], bound[:3]), (crop_w, crop_h)


def crop_final(img, size=512, quad=None, blur_kernel=None, borderMode=cv2.BORDER_REFLECT, upsample=2, min_size=256):
    """Warp img onto the quad; the area outside the source image is reflected and blurred. None if the quad is too small."""
    orig_size = min(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
    if min_size is not None and orig_size < min_size:
        return None
    mat, crop_size = crop_affine(quad, size)
    crop_w, crop_h = crop_size
    if upsample is None or upsample == 1:
        crop_img = cv2.warpAffine(np.array(img), mat, crop_size, flags=cv2.INTER_LANCZOS4, borderMode=borderMode)
    else:
        crop_size_large = (crop_w * upsample, crop_h * upsample)
        crop_img = cv2.warpAffine(np.array(img), upsample * mat, crop_size_large, flags=cv2.INTER_LANCZOS4, borderMode=borderMode)
        crop_img = cv2.resize(crop_img, crop_size, interpolation=cv2.INTER_AREA)
    empty = np.ones_like(img) * 255
    crop_mask = cv2.warpAffine(empty, mat, crop_size)
    size -= 1
    mask_kernel = int(size * 0.02) * 2 + 1
    blur_kernel = int(size * 0.03) * 2 + 1 if blur_kernel is None else blur_kernel
    if crop_mask.mean() < 255:
        blur_mask = cv2.blur(crop_mask.astype(np.float32).mean(2), (mask_kernel, mask_kernel)) / 255.0
        blur_mask = blur_mask[..., np.newaxis]
        blurred_img = cv2.blur(crop_img, (blur_kernel, blur_kernel), 0)
        crop_img = (crop_img * blur_mask + blurred_img * (1 - blur_mask)).astype(np.uint8)
    return crop_img


def warp_like(img, quad, size=512, flags=cv2.INTER_LINEAR):
    """Warp a mask (or any image) with the affine of crop_final(img, size, quad); the outside is filled with 0."""
    mat, crop_size = crop_affine(quad, size)
    return cv2.warpAffine(np.array(img), mat, crop_size, flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def crop_image(img, mat, crop_w, crop_h, borderMode=cv2.BORDER_CONSTANT):
    """Plain affine crop (the 3DDFA pass looks at this one)."""
    return cv2.warpAffine(np.array(img), mat, (crop_w, crop_h), flags=cv2.INTER_LANCZOS4, borderMode=borderMode)


def P2sRt(P):
    """Decompose the 3DDFA affine camera matrix P (3x4) into scale, rotation (3x3) and 3-d translation."""
    t3d = P[:, 3]
    R1 = P[0:1, :3]
    R2 = P[1:2, :3]
    s = (np.linalg.norm(R1) + np.linalg.norm(R2)) / 2.0
    r1 = R1 / np.linalg.norm(R1)
    r2 = R2 / np.linalg.norm(R2)
    r3 = np.cross(r1, r2)
    return s, np.concatenate((r1, r2, r3), 0), t3d


def matrix2angle(R):
    """Euler angles (yaw, pitch, roll, radians) of a 3DDFA rotation matrix."""
    if R[2, 0] > 0.998:
        z = 0
        x = np.pi / 2
        y = z + atan2(-R[0, 1], -R[0, 2])
    elif R[2, 0] < -0.998:
        z = 0
        x = -np.pi / 2
        y = -z + atan2(R[0, 1], R[0, 2])
    else:
        x = asin(R[2, 0])
        y = atan2(R[2, 1] / cos(x), R[2, 2] / cos(x))
        z = atan2(R[1, 0] / cos(x), R[0, 0] / cos(x))
    return x, y, z
