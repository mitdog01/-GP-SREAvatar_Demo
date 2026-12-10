import os
import os.path as osp
import sys


class Config:
    ## shape
    smflix_uvmap_shape = (1024, 1024)  # height, width
    triplane_shape_3d = (2, 2, 2)  # meter
    triplane_shape = (32, 128, 128)  # feat_dim, height, width
    face_patch_shape = (256, 256)  # height, width

    ## train
    lr = 1e-3  # avatar base lr (scale / rgb / rgb_aux / seg use x10). /10 after 75% of the iterations
    smflix_param_lr = 1e-3  # per-frame SMFLIX parameters of the generated splits
    boundary_thr = 0.02
    end_epoch = 5  # set by set_args from num_epoch / init_epoch
    img_kernel_ratio = 0.015
    patch_kernel_ratio = 0.06

    ## loss functions
    rgb_loss_weight = 0.8
    ssim_loss_weight = 0.2
    lpips_loss_weight = 1.0
    depth_loss_weight = 0.01
    head_no_pose_offset = False  # True: no pose-dependent offset (mean_offset_offset) on the whole head (is_head: Head/Eye/Jaw/Neck Gaussians), not only the face expression region and eyes. rendering only: training keeps False. viewer.py turns it on unless --head_pose_offset


    ## training (avatar/main/train.py)
    # every epoch shuffles two passes:
    #   head pass: head_splits face frames + the open / closed captured face-patch anchors
    #   body pass: body_splits SCAIL-2 frames + real_splits full images with their SR part crops
    # one Adam for both passes; each pass updates only its own rows (PERSONA.row_mask_head / row_mask_body), so the head pass
    # cannot drag the shoulders and the body pass cannot redo the head. triplane and the pose-dependent MLP are trained by both
    is_train = False  # set by set_args: True in train.py
    init_epoch = None  # train.py --init_epoch: continue from snapshot_{init_epoch} in the same model_dir. None: from scratch
    num_epoch = 5  # epochs of one run: snapshot_0 .. snapshot_4 from scratch
    resume = False  # train.py --resume: continue snapshot_{init_epoch} as saved (per-frame params, identity, Adam state) instead of fine-tuning from it
    # head pass
    head_splits = ('generated_face_0',)  # LivePortrait face crops of the neutral head turns, with the HyPlaneHead orbit frames merged in
    head_frame_interval = 1  # subsampling of the head_splits frames
    head_anchor_ratio = 1.0  # captured face-patch anchor iterations per face frame. 0 disables the anchor
    head_anchor_closed_frac = 0.5  # share of those anchors that use the closed-eye patch (captured/face_patches_closed, preprocess/tools/run_closed_anchor.py)
    head_geo_weight = 0.1  # depth / normal / seg weight of the face frames (same as the real anchors)
    # body pass
    body_splits = ('generated_3', 'generated_7')  # SCAIL-2 body frames (preprocess/tools/run_generated_scail.py)
    body_frame_interval = 1
    real_splits = ('captured', 'captured_sr')  # body anchors: the full real images with their part crops, together 1:1 with the body frames
    body_anchor_ratio = 1.0  # real anchor iterations per body frame, split evenly over real_splits
    vis_interval = 25  # frame interval of the sanity renders (train.py save_vis)
    # part crops of the real anchors (preprocess/tools/crop_seg_parts.py; SR'd for captured_sr by run_captured.py)
    parts_patch_dir = {'captured': 'parts_crop', 'captured_sr': 'parts_crop_sr'}  # <split>/<dir>/<part>/{images,bbox}/<frame>.*
    parts_patch_names = ('ubody', 'lbody', 'l_arm', 'r_arm', 'l_upper_arm', 'r_upper_arm', 'l_lower_arm', 'r_lower_arm', 'l_hand', 'r_hand', 'upper_leg', 'lower_leg', 'foot')  # head left out: the face patch covers it
    parts_patch_weight = 0.1  # image and mask loss weight of every part crop
    body_patch_dirs = {}  # 'part_<name>' -> '<name>', filled by set_args(parts=...). {} = no part patches
    body_patch_weight = {}

    ## others
    num_thread = 2 # each DataLoader worker holds a 0.59GB CUDA context (smflix import)
    num_gpus = 1
    batch_size = 1  # Gaussian splatting renderer only supports batch_size==1

    ## directory
    cur_dir = osp.dirname(os.path.abspath(__file__))
    root_dir = osp.join(cur_dir, '..')
    data_dir = osp.join(root_dir, 'data')
    output_dir = osp.join(root_dir, 'output')
    model_dir = osp.join(output_dir, 'model_dump')
    vis_dir = osp.join(output_dir, 'vis')
    log_dir = osp.join(output_dir, 'log')
    result_dir = osp.join(output_dir, 'result')
    human_model_path = osp.join('..', 'common', 'utils', 'human_model_files')

    def set_args(self, subject_id, is_train=False, init_epoch=None, parts=None, model_dir=None):
        # model_dir: where the snapshots of this avatar are, when it is not output/model_dump/<subject_id> (viewer.py:
        # a downloaded avatar under <repo>/avatars). it is used as given and not created
        self.subject_id = subject_id
        # is_train (train.py): from scratch, or continue from snapshot_{init_epoch}; snapshot_{init+1}.. go to the same model_dir.
        # parts: 'all', 'none' or a comma-separated subset of parts_patch_names -> body_patch_dirs / body_patch_weight
        self.is_train = is_train
        self.init_epoch = init_epoch
        if self.is_train:
            self.end_epoch = self.num_epoch if self.init_epoch is None else self.init_epoch + 1 + self.num_epoch
            names = list(self.parts_patch_names) if parts in (None, 'all') else [x for x in parts.split(',') if x and x != 'none']
            assert all(n in self.parts_patch_names for n in names), 'unknown part in ' + str(parts) + ', expected ' + ','.join(self.parts_patch_names)
            self.body_patch_dirs = {'part_' + n: n for n in names}
            self.body_patch_weight = {'part_' + n: self.parts_patch_weight for n in names}
        self.model_dir = osp.join(self.model_dir, subject_id) if model_dir is None else model_dir
        self.result_dir = osp.join(self.result_dir, subject_id)
        self.log_dir = osp.join(self.log_dir, subject_id) # per-subject logs
        if model_dir is None:
            os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.result_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)


cfg = Config()

sys.path.insert(0, osp.join(cfg.root_dir, 'common'))
from utils.dir import add_pypath, make_folder

add_pypath(osp.join(cfg.data_dir))
make_folder(cfg.model_dir)
make_folder(cfg.vis_dir)
make_folder(cfg.log_dir)
make_folder(cfg.result_dir)
