"""Shared math of the HyPlaneHead orbit pipeline: tools/run_hyplane_pti.py, tools/run_hyplane_orbit.py and
prepare_training_video_generation/set_orbit_camera.py.

Frames. The captured SMFLIX fit lives in the captured camera frame (OpenCV: x right, y down, z forward; the person
faces -z, root_pose ~ (pi, 0, 0)). HyPlaneHead's canonical head lives in the EG3D world (y up, face toward +z, the
frontal camera at z = 2.7). For a frontal head the two differ by EG3D_TO_CV = diag(1, -1, -1); FRONTAL is the SMFLIX
Head-joint orientation of a person facing the camera, so head_rotation_rel() is the head's rotation relative to that.

Similarity. X_captured = s R X_eg3d + t. similarity_init() gives the analytic start (SCALE_INIT, the head rotation,
the Head joint plus the measured pivot offset); set_orbit_camera.py refines it. The numbers were measured on three
subjects with the triangulation-based calibration (scale 0.46-0.49, pivot 2 cm from the Head joint). The SMFLIX head
rotation and the 3DDFA pose that labels the PTI target disagree by 5-9 deg per axis (measured on the same three), which
is why the label comes from 3DDFA (the estimator HyPlaneHead's training labels came from) and this start is refined.
"""
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

EG3D_TO_CV = np.diag([1.0, -1.0, -1.0])
FRONTAL = np.diag([1.0, -1.0, -1.0])
HEAD_CHAIN = (3, 6, 9, 12, 15)  # Spine_1, Spine_2, Spine_3, Neck, Head (SMPL-X joint ids; body_pose row = id - 1)
SCALE_INIT = 0.47  # metres per EG3D unit
PIVOT_OFFSET = np.array([-0.012, -0.021, -0.020])  # EG3D origin relative to the SMFLIX Head joint, head-frame axes
EG3D_RADIUS = 2.7
EG3D_INTRINSICS = np.array([[4.2647, 0, 0.5], [0, 4.2647, 0.5], [0, 0, 1]])  # normalized (FOV 18.837 deg)


def _aa(x):
    return axis_angle_to_matrix(torch.FloatTensor(np.asarray(x, dtype=np.float32).reshape(-1, 3)))


def head_rotation(params):
    """Global rotation (3x3) of the Head joint in the captured camera frame, from root_pose and body_pose."""
    R = _aa(params['root_pose'])[0]
    body = _aa(params['body_pose'])
    for j in HEAD_CHAIN:
        R = R @ body[j - 1]
    return R.numpy().astype(np.float64)


def head_rotation_rel(params):
    """Head rotation relative to a frontal head (identity for a person looking straight at the camera)."""
    return head_rotation(params) @ FRONTAL.T


def similarity_init(params, head_joint):
    """Analytic start of (s, R, t) with X_captured = s R X_eg3d + t."""
    R_rel = head_rotation_rel(params)
    R = R_rel @ EG3D_TO_CV
    t = np.asarray(head_joint, dtype=np.float64) + R_rel @ PIVOT_OFFSET
    return SCALE_INIT, R, t


def view_transform(cam2world, s, R, t):
    """One EG3D view (cam2world 4x4) as a rigid transform of the captured frame: x_cam = R_p X_captured + t_p, with
    the camera coordinates scaled by s so the metric mesh projects with the EG3D intrinsics."""
    w2c = np.linalg.inv(np.asarray(cam2world, dtype=np.float64).reshape(4, 4))[:3]
    R_e, t_e = w2c[:, :3], w2c[:, 3]
    R_p = R_e @ R.T
    t_p = s * t_e - R_e @ R.T @ t
    return R_p, t_p


def rigid_params(params, R_p, t_p, j0):
    """The fit expressed in a frame rotated by R_p and moved by t_p: root_pose' = R_p R_root and
    trans' = R_p (j0 + trans) - j0 + t_p, with j0 the rest pelvis of this identity (the SMPL-X root rotates about it
    and transl is added afterwards). Every other parameter is unchanged."""
    R_new = np.asarray(R_p, dtype=np.float64) @ _aa(params['root_pose'])[0].numpy().astype(np.float64)
    aa = matrix_to_axis_angle(torch.FloatTensor(R_new)).numpy().astype(np.float64)
    trans = np.asarray(params['trans'], dtype=np.float64).reshape(3)
    trans_new = R_p @ (j0 + trans) - j0 + t_p
    out = dict(params)
    out['root_pose'] = aa.reshape(3).tolist()
    out['trans'] = trans_new.reshape(3).tolist()
    return out


def pixel_intrinsics(intrinsics, res):
    """Normalized EG3D intrinsics (9) -> focal / princpt in pixels of a res x res render."""
    K = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
    return [float(K[0, 0] * res), float(K[1, 1] * res)], [float(K[0, 2] * res), float(K[1, 2] * res)]
