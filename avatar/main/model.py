import torch
import torch.nn as nn
from torch.nn import functional as F
from nets.module import PERSONA, SMFLIXParamDict, GaussianRenderer
from nets.layer import MeshRenderer, rasterize
from nets.loss import ImgLoss, GeoLoss, LaplacianReg, TVReg
from utils.smflix import smflix
from pytorch3d.structures import Meshes
from pytorch3d.transforms import axis_angle_to_matrix
from kornia.filters import spatial_gradient
import copy
import os.path as osp
from config import cfg

# for debug
DEBUG_VIS = True
DEBUG_VIS_TAG = ''
DEBUG_VIS_SEEN = set()

def save_img_panel(save_path, pred, gt, loss=None, idx=0):
    import cv2
    import numpy as np

    def to_bgr(x):
        x = x[idx].detach().float().cpu().numpy().transpose(1,2,0)[:,:,::-1]
        return np.clip(x*255, 0, 255).astype(np.uint8)

    panels = [('pred', to_bgr(pred)), ('gt', to_bgr(gt))]
    if loss is not None:
        loss_map = loss[idx].detach().float().mean(0).cpu().numpy()
        loss_map = (loss_map - loss_map.min()) / (loss_map.max() - loss_map.min() + 1e-8)
        loss_map = cv2.applyColorMap((loss_map*255).astype(np.uint8), cv2.COLORMAP_JET)
        panels.append(('loss %.4f' % loss[idx].mean().item(), loss_map))

    out = []
    for name, img in panels:
        header = np.full((24, img.shape[1], 3), 255, dtype=np.uint8)
        cv2.putText(header, name, (5,17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
        out.append(np.concatenate((header, img), 0))
    cv2.imwrite(save_path, np.concatenate(out, 1))

def vis_img_loss(loss, renders, data, idx=0):
    import os
    import os.path as osp

    pairs = {
        'img':                  lambda: (renders['img_w_bg'], data['img']),
        'img_albedo':           lambda: (renders['img_w_albedo_bg'], data['albedo']),
        'img_refined':          lambda: (renders['img_refined_w_bg'], data['img']),
        'img_aux_refined':      lambda: (renders['img_aux_refined_w_bg'], data['img']),
        'img_boundary':         lambda: (renders['img_w_bg_geo_detach']*renders['boundary'], renders['img_aux_w_bg']*renders['boundary']),
        'img_boundary_refined': lambda: (renders['img_refined_w_bg_geo_detach']*renders['boundary_refined'], renders['img_aux_refined_w_bg']*renders['boundary_refined']),
        'patch_face':           lambda: (renders['patch_face'], data['face_patch']),
    }
    pairs.update({'patch_' + key: (lambda key=key: (renders['patch_' + key], data['body_patch'][key])) for key in cfg.body_patch_dirs})

    # one panel set per (split, kind): the same split feeds both passes with different losses
    split = str(data['split'][idx]) + ('_' + str(data['kind'][idx]) if 'kind' in data else '')
    if (DEBUG_VIS_TAG, split) in DEBUG_VIS_SEEN:
        return
    DEBUG_VIS_SEEN.add((DEBUG_VIS_TAG, split))

    save_root_path = osp.join(cfg.model_dir, 'debug_vis')
    os.makedirs(save_root_path, exist_ok=True)
    prefix = DEBUG_VIS_TAG + '_' + split + '_' + str(int(data['frame_idx'][idx]))
    for name, get_pair in pairs.items():
        if name not in loss or name not in pairs:
            continue
        try:
            pred, gt = get_pair()
        except KeyError: # a render the current pass does not produce
            continue
        save_img_panel(osp.join(save_root_path, prefix + '_' + name + '.jpg'), pred, gt, loss[name], idx)
    if 'img_weight' in renders: # avatar | GT | image-loss weight (boundary band): red 1, blue 0.1
        save_img_panel(osp.join(save_root_path, prefix + '_img_weight.jpg'), renders['img_w_bg'], data['img'], renders['img_weight'].repeat(1,3,1,1), idx)

class Model(nn.Module):
    def __init__(self, persona, smflix_param_dict):
        super(Model, self).__init__()
        self.persona = persona
        self.smflix_param_dict = smflix_param_dict
        self.gaussian_renderer = GaussianRenderer()
        self.mesh_renderer = MeshRenderer()
        self.smflix_layer = copy.deepcopy(smflix.layer)

        self.img_loss = ImgLoss()
        self.geo_loss = GeoLoss()
        self.lap_reg = LaplacianReg(smflix.vertex_num_upsampled, smflix.face_upsampled)
        self.lap_reg_lr = LaplacianReg(smflix.vertex_num, smflix.face)
        self.tv_reg = TVReg()

        if cfg.is_train:
            # one Adam for both passes: every avatar parameter plus the per-frame SMFLIX params of the generated splits.
            # train.py keeps each pass inside its own rows (the gradient mask, and the update reverted outside the mask).
            # the per-frame params of the captured family stay at the preprocess fit: the anchors repeat every other
            # iteration, and with no face term on the body pass their eye poses would drift
            frame = [x for x in self.smflix_param_dict.get_optimizable_params() if '_captured_' not in x['name']]
            self.optimizable_params = self.persona.get_optimizable_params() + frame
            self.eval_modules = [self.img_loss]
        else:
            self.optimizable_params = self.persona.get_optimizable_params()
            if smflix_param_dict is not None:
                self.optimizable_params += self.smflix_param_dict.get_optimizable_params()
            self.eval_modules = [self.img_loss]


    def get_smflix_outputs(self, smflix_param, cam_param):
        root_pose = smflix_param['root_pose'].view(1,3)
        body_pose = smflix_param['body_pose'].view(1,(len(smflix.joint['part_idx']['body'])-1)*3)
        jaw_pose = smflix_param['jaw_pose'].view(1,3)
        leye_pose = smflix_param['leye_pose'].view(1,3)
        reye_pose = smflix_param['reye_pose'].view(1,3)
        lhand_pose = smflix_param['lhand_pose'].view(1,len(smflix.joint['part_idx']['lhand'])*3)
        rhand_pose = smflix_param['rhand_pose'].view(1,len(smflix.joint['part_idx']['rhand'])*3)
        expr = smflix_param['expr'].view(1,smflix.expr_param_dim)
        eyelid = smflix_param['eyelid'].view(1,2)
        trans = smflix_param['trans'].view(1,3)

        shape = self.persona.shape_param[None]
        betas_head = self.persona.betas_head[None]
        face_offset = self.persona.face_offset[None].float().cuda()
        joint_offset = smflix.get_joint_offset(self.persona.joint_offset[None])

        # camera coordinate system
        output = self.smflix_layer(global_orient=root_pose, body_pose=body_pose, jaw_pose=jaw_pose, leye_pose=leye_pose, reye_pose=reye_pose, left_hand_pose=lhand_pose, right_hand_pose=rhand_pose, expression=expr, eyelid=eyelid, betas=shape, betas_head=betas_head, transl=trans, face_offset=face_offset, joint_offset=joint_offset)
        vert, kpt = output.vertices[0], output.joints[0,smflix.kpt['idx'],:]

        # camera coordinate system -> world coordinate system
        vert = torch.matmul(torch.inverse(cam_param['R']), (vert - cam_param['t'].view(1,3)).permute(1,0)).permute(1,0)
        kpt = torch.matmul(torch.inverse(cam_param['R']), (kpt - cam_param['t'].view(1,3)).permute(1,0)).permute(1,0)
        return vert, kpt

    def render_mask(self, asset, cam_param, render_shape):
        asset_mask = {k: torch.ones_like(v) if k == 'rgb' else v for k,v in asset.items()}
        mask = self.gaussian_renderer(asset_mask, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img'][0,None,:,:]
        return mask

    def render_img_aux(self, asset, cam_param, render_shape, bg, mask):
        asset_img_aux = {k: torch.sigmoid(self.persona.rgb_aux) if k == 'rgb' else v.detach() for k,v in asset.items()} # color: rgb_aux, geo: detach
        img_aux = self.gaussian_renderer(asset_img_aux, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img']
        img_aux = img_aux + bg*(1-mask).detach()
        return img_aux

    def render_img_geo_detach(self, asset, cam_param, render_shape, bg, mask):
        asset_geo_detach = {k: v if k == 'rgb' else v.detach() for k,v in asset.items()}
        img_geo_detach = self.gaussian_renderer(asset_geo_detach, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img']
        img_geo_detach = img_geo_detach + bg*(1-mask).detach()
        return img_geo_detach

    def render_hand_img(self, asset, cam_param, render_shape):
        hand_img = []
        for hand_type in ('right', 'left'):
            if hand_type == 'right':
                is_hand = self.persona.is_rhand
            else:
                is_hand = self.persona.is_lhand
            asset_hand = {k: v[is_hand,:] for k,v in asset.items()}
            asset_hand = {k: v if k == 'rgb' else v.detach() for k,v in asset_hand.items()} # detach geometry
            hand_img.append(self.gaussian_renderer(asset_hand, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img'])
        hand_img = torch.cat(hand_img)
        return hand_img

    def render_hand_mask(self, asset, cam_param, render_shape):
        hand_mask = []
        for hand_type in ('right', 'left'):
            if hand_type == 'right':
                is_hand = self.persona.is_rhand
            else:
                is_hand = self.persona.is_lhand
            asset_hand = {k: v[is_hand,:] for k,v in asset.items()}
            asset_hand = {k: torch.ones_like(v) if k == 'rgb' else v for k,v in asset_hand.items()}
            hand_mask.append(self.gaussian_renderer(asset_hand, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img'][0][None])
        hand_mask = torch.cat(hand_mask)
        return hand_mask

    def render_face_img(self, asset, cam_param, render_shape, bg, mask, rgb_mode=None):
        is_face = ((self.persona.is_face_expr + self.persona.is_eye) > 0).float()[:,None]
        if rgb_mode is None:
            asset_img = {k: v*is_face if k == 'rgb' else v for k,v in asset.items()} # black background color for others
        elif rgb_mode == 'init':
            asset_img = {k: torch.sigmoid(self.persona.rgb_orig)*is_face if k == 'rgb' else v for k,v in asset.items()} # constant initial rgb for the face black background color for others
        elif rgb_mode == 'aux':
            asset_img = {k: torch.sigmoid(self.persona.rgb_aux)*is_face if k == 'rgb' else v for k,v in asset.items()} # auxiliary rgb for the face black background color for others
        img_face = self.gaussian_renderer(asset_img, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img']
        img_face = img_face + bg*(1-mask)
        return img_face

    # a part-crop render composited over bg outside mask. the part-crop counterpart of render_face_img (which keeps
    # its face vertex mask)
    def render_patch_img(self, asset, cam_param, render_shape, bg, mask):
        img_patch = self.gaussian_renderer(asset, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img']
        return img_patch + bg*(1-mask)

    # the image and mask losses of one part crop. r: its 'img' and 'mask' renders. weight_img: per-pixel weight of the
    # image term, weight: of the mask term, lpips_gt_mask: LPIPS sees GT outside this mask
    def patch_losses(self, loss, key, r, gt, mask_gt, weight_img, weight, lpips_gt_mask):
        loss['patch_' + key] = self.img_loss(r['img'], gt, lpips_gt_mask) * weight_img
        loss['patch_mask_' + key] = torch.abs(r['mask'] - mask_gt) * weight

    def render_face_mask(self, asset, cam_param, render_shape):
        is_face = ((self.persona.is_face_expr + self.persona.is_eye) > 0)
        asset_mask = {k: torch.zeros_like(v) if k == 'rgb' else v for k,v in asset.items()}
        asset_mask['rgb'][is_face,:] = 1
        mask_face = self.gaussian_renderer(asset_mask, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img'][0,None,:,:]
        return mask_face

    def render_eye_mask(self, asset, cam_param, render_shape):
        asset_mask = {k: torch.zeros_like(v) if k == 'rgb' else v for k,v in asset.items()}
        asset_mask['rgb'][self.persona.is_eye,:] = 1
        mask_eye = self.gaussian_renderer(asset_mask, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img'][0,None,:,:]
        return mask_eye

    def render_depth(self, asset, cam_param, render_shape):
        xyz = torch.matmul(cam_param['R'], asset['mean_3d'].permute(1,0)).permute(1,0) + cam_param['t'].view(1,3) # world coordinate -> camera coordinate
        asset_depth = {k: xyz[:,2,None].repeat(1,3) if k == 'rgb' else v.detach() for k,v in asset.items()}
        depth = self.gaussian_renderer(asset_depth, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img']
        depth = depth[0,None,:,:]
        return depth

    def render_normal(self, asset, cam_param, render_shape):
        xyz = torch.matmul(cam_param['R'], asset['mean_3d'].permute(1,0)).permute(1,0) + cam_param['t'].view(1,3) # world coordinate -> camera coordinate
        normal = Meshes(verts=xyz[None], faces=torch.LongTensor(smflix.face_upsampled).cuda()[None]).verts_normals_packed().reshape(smflix.vertex_num_upsampled,3)
        normal = torch.stack((normal[:,0], -normal[:,1], -normal[:,2]),1) # flip y-axis and z-axis to match the convention
        asset_normal = {k: normal if k == 'rgb' else v for k,v in asset.items()}
        normal = self.gaussian_renderer(asset_normal, render_shape, cam_param, bg=torch.ones((3)).float().cuda()*-1)['img']
        normal = (normal + 1)/2. # [0,1]
        return normal

    def render_seg(self, asset, cam_param, render_shape):
        asset_seg = {k: torch.sigmoid(self.persona.seg) if k == 'rgb' else v for k,v in asset.items()}
        seg = self.gaussian_renderer(asset_seg, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img']
        return seg

    def render_hand_mesh(self, xyz, cam_param, render_shape):
        # rasterize mesh
        fragments_rhand = rasterize(xyz[None,smflix.rhand_vertex_idx,:], smflix.rhand_face, {k: v[None] for k,v in cam_param.items()}, render_shape)
        fragments_lhand = rasterize(xyz[None,smflix.lhand_vertex_idx,:], smflix.lhand_face, {k: v[None] for k,v in cam_param.items()}, render_shape)

        # get foreground mask
        mask_rhand = (fragments_rhand.pix_to_face[0,:,:,0] != -1)
        mask_lhand = (fragments_lhand.pix_to_face[0,:,:,0] != -1)
        mask_hand = torch.stack((mask_rhand, mask_lhand)).float()
        return mask_hand


    def render_face_mesh(self, xyz, cam_param, render_shape, add_mouth_in=False):
        # get face mask
        is_face = torch.zeros((smflix.vertex_num)).float().cuda()
        is_face[smflix.layer.lbs_weights.argmax(1)==smflix.joint['name'].index('R_Eye')] = 1
        is_face[smflix.layer.lbs_weights.argmax(1)==smflix.joint['name'].index('L_Eye')] = 1
        is_face[torch.from_numpy(smflix.expr_vertex_idx).long().cuda()] = 1
        is_face = is_face[None,:]

        # downsample mesh
        vertex_idx = smflix.lr_idx_to_hr_idx(torch.arange(smflix.vertex_num))
        xyz = xyz[None,vertex_idx,:]

        # render
        cam_param = {k: v[None] for k,v in cam_param.items()}
        if not add_mouth_in:
            mask_face = self.mesh_renderer(is_face, xyz, smflix.face, cam_param, render_shape)[0]
        else:
            mask_face = self.mesh_renderer(is_face, xyz, smflix.face_with_mouth_in, cam_param, render_shape)[0]
        return mask_face

    def render_eye_mesh(self, xyz, cam_param, render_shape):
        # get eye mask
        is_eye = torch.zeros((smflix.vertex_num)).float().cuda()
        is_eye[smflix.layer.lbs_weights.argmax(1)==smflix.joint['name'].index('R_Eye')] = 1
        is_eye[smflix.layer.lbs_weights.argmax(1)==smflix.joint['name'].index('L_Eye')] = 1
        is_eye = is_eye[None,:]

        # downsample mesh
        vertex_idx = smflix.lr_idx_to_hr_idx(torch.arange(smflix.vertex_num))
        xyz = xyz[None,vertex_idx,:]

        # render
        cam_param = {k: v[None] for k,v in cam_param.items()}
        mask_eye = self.mesh_renderer(is_eye, xyz, smflix.face, cam_param, render_shape)[0]
        return mask_eye

    def get_boundary(self, asset, pos_enc, cam_param, render_shape, mask, mask_face, vertex_mask=None, kernel_ratio=cfg.img_kernel_ratio):

        # Gaussian positions in the template space
        pos_enc = pos_enc - torch.mean(pos_enc,0)[None,:]

        # render positional encoding map
        r = (pos_enc[:,0] / (cfg.triplane_shape_3d[0]/2) + 1)/2 # [0,1]
        g = (pos_enc[:,1] / (cfg.triplane_shape_3d[1]/2) + 1)/2 # [0,1]
        b = (pos_enc[:,2] / (cfg.triplane_shape_3d[2]/2) + 1)/2 # [0,1]
        rgb = torch.stack((r,g,b),1)
        if vertex_mask is not None:
            asset_render = {k: rgb*vertex_mask if k == 'rgb' else v for k,v in asset.items()}
        else:
            asset_render = {k: rgb if k == 'rgb' else v for k,v in asset.items()}
        pos_enc_render = self.gaussian_renderer(asset_render, render_shape, cam_param, bg=torch.zeros((3)).float().cuda())['img'][None,:,:,:]

        # apply sobel filter to get boundary
        grad = spatial_gradient(pos_enc_render, mode='sobel', order=1) # (1, 3, 2, height, width)
        grad_mag = torch.norm(grad, dim=2).mean(dim=1)[0] # (height, width)
        boundary = (grad_mag > cfg.boundary_thr).float()[None,:,:] # (1, height, width)

        # ignore face inside and dilate boundary
        boundary = boundary * (1 - mask_face)
        if (mask > 0.9).sum() > 0:
            kernel_size = self.get_kernel_size((mask>0.9).float(), kernel_ratio)
            # dilation as max_pool2d: kornia's (H,W,k*k) unfold runs out of memory on the SR part crops
            k = kernel_size + (1 - kernel_size % 2)
            boundary = F.max_pool2d(boundary[None], k, stride=1, padding=k//2)[0]
        return boundary

    # the GT person mask resampled to the face patch: LPIPS of the face-patch anchor sees GT outside it
    def face_patch_mask(self, mask, bbox):
        H, W = mask.shape[2:]
        ph, pw = cfg.face_patch_shape
        x, y, w, h = [bbox[:,i].float().cuda()[:,None] for i in range(4)]
        gx = x + torch.arange(pw).float().cuda()[None] * w / pw    # (B, pw) image pixel coordinates
        gy = y + torch.arange(ph).float().cuda()[None] * h / ph    # (B, ph)
        grid = torch.stack([((2*gx + 1) / W - 1)[:,None,:].expand(-1, ph, -1), ((2*gy + 1) / H - 1)[:,:,None].expand(-1, -1, pw)], 3) # (B, ph, pw, 2), align_corners=False
        return F.grid_sample(mask, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

    def get_kernel_size(self, mask, ratio):
        if mask.ndim == 3:
            mask = mask[0]
        ys, xs = torch.where(mask > 0)
        size = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
        kernel_size = int(round(float(ratio * size)))
        if kernel_size % 2 == 0:
            kernel_size += 1
        return kernel_size

    # one iteration of train.py (mode 'train'; batch_size 1, so a batch holds a single kind) or a test render (mode 'test').
    #   head_syn:    a generated face frame. image / geometry losses on the face crop + the regularizers restricted to the head Gaussians
    #   head_anchor: the captured face patch (open or closed eye). a light face-patch anchor, no other term
    #   body_syn:    a generated body frame. image / geometry losses + the regularizers
    #   body_anchor: a real full image (cfg.real_splits) with its part crops
    def forward(self, data, mode):
        batch_size = data['img'].shape[0]

        is_train = mode == 'train'
        kind = data['kind'][0] if is_train else ''
        is_face_anchor, is_gen_face, is_body = kind == 'head_anchor', kind == 'head_syn', kind.startswith('body')

        # background color for renderings
        bg_black = torch.zeros((3)).float().cuda()
        bg_white = torch.ones((3)).float().cuda()

        # placeholder. a render is gathered only for the kinds that use it
        smflix_verts = {'lr': [], 'hr': []}
        assets = {'mean_3d': [], 'scale': [], 'rotation': [], 'opacity': [], 'rgb': []}
        assets_refined = {'mean_3d': [], 'scale': [], 'rotation': [], 'opacity': [], 'rgb': []}
        offsets = {'mean_offset': [], 'mean_offset_offset': []}
        renders, mesh_renders = {}, {}
        renders_patch = {key: {'mask': [], 'img': [], 'boundary': []} for key in cfg.body_patch_dirs} if is_body else {}

        # forward
        for i in range(batch_size):
            cam_param = {k: v[i] for k,v in data['cam_param'].items()}
            cam_param_face = {k: v[i] for k,v in data['cam_param_face'].items()}

            # get assets and offsets
            smflix_param = self.smflix_param_dict([data['split'][i]], [data['frame_idx'][i]])[0]
            asset, asset_refined, offset, vert_neutral_pose, vert = self.persona(smflix_param, cam_param)

            # gather assets and offsets
            for key in ['mean_3d', 'scale', 'rotation', 'opacity', 'rgb']:
                assets[key].append(asset[key])
            for key in ['mean_3d', 'scale', 'rotation', 'opacity', 'rgb']:
                assets_refined[key].append(asset_refined[key])
            for key in ['mean_offset', 'mean_offset_offset']:
                offsets[key].append(offset[key])

            # smflix outputs
            smflix_vert, smflix_kpt = self.get_smflix_outputs(smflix_param, cam_param)
            smflix_verts['lr'].append(smflix_vert); smflix_verts['hr'].append(vert);

            r, mr = {}, {}
            if is_face_anchor:
                # the captured face patch only, no full image. eye visibility in the same face crop, with Gaussian gradients enabled
                r['mask_patch_face'] = self.render_face_mask(asset, cam_param_face, cfg.face_patch_shape)
                r['patch_face'] = self.render_face_img(asset, cam_param_face, cfg.face_patch_shape, data['face_patch'][i], r['mask_patch_face'])
                r['patch_face_init'] = self.render_face_img(asset, cam_param_face, cfg.face_patch_shape, data['face_patch'][i], r['mask_patch_face'], 'init')
                r['mask_eye'] = self.render_eye_mask(asset, cam_param_face, cfg.face_patch_shape)
                with torch.no_grad():
                    mr['mask_patch_face'] = self.render_face_mesh(smflix_vert, cam_param_face, cfg.face_patch_shape).detach()
                    mr['mask_eye'] = self.render_eye_mesh(smflix_vert, cam_param_face, cfg.face_patch_shape).detach()
            else:
                render_shape = tuple(data['img'][i].shape[1:])

                # image and mask
                r['mask'] = self.render_mask(asset, cam_param, render_shape)
                r['mask_refined'] = self.render_mask(asset_refined, cam_param, render_shape)
                img_render = self.gaussian_renderer(asset, render_shape, cam_param, bg=bg_black)['img']
                img_render_refined = self.gaussian_renderer(asset_refined, render_shape, cam_param, bg=bg_black)['img']
                if is_train:
                    r['img_w_bg'] = img_render + data['img'][i]*(1-r['mask'])
                    r['img_refined_w_bg'] = img_render_refined + data['img'][i]*(1-r['mask_refined'])
                else: # test: white background
                    r['img'] = img_render + bg_white[:,None,None]*(1-r['mask'])
                    r['img_refined'] = img_render_refined + bg_white[:,None,None]*(1-r['mask_refined'])
                if is_body:
                    r['img_w_albedo_bg'] = img_render + data['albedo'][i]*(1-r['mask'])
                    r['img_aux_w_bg'] = self.render_img_aux(asset, cam_param, render_shape, data['img'][i], r['mask'])
                    r['img_aux_refined_w_bg'] = self.render_img_aux(asset_refined, cam_param, render_shape, data['img'][i], r['mask_refined'])
                    r['img_w_bg_geo_detach'] = self.render_img_geo_detach(asset, cam_param, render_shape, data['img'][i], r['mask'])
                    r['img_refined_w_bg_geo_detach'] = self.render_img_geo_detach(asset_refined, cam_param, render_shape, data['img'][i], r['mask_refined'])

                # depth, normal and part segmentation
                r['depth'] = self.render_depth(asset, cam_param, render_shape)
                r['depth_refined'] = self.render_depth(asset_refined, cam_param, render_shape)
                r['normal'] = self.render_normal(asset, cam_param, render_shape)
                r['normal_refined'] = self.render_normal(asset_refined, cam_param, render_shape)
                if is_train:
                    r['seg'] = self.render_seg(asset, cam_param, render_shape)
                    r['seg_refined'] = self.render_seg(asset_refined, cam_param, render_shape)

                # hand
                if is_body:
                    r['img_hand'] = self.render_hand_img(asset, cam_param, render_shape)
                    r['mask_hand'] = self.render_hand_mask(asset, cam_param, render_shape)
                    with torch.no_grad():
                        mr['mask_hand'] = self.render_hand_mesh(smflix_vert, cam_param, render_shape).detach()

                # face and eye. the body kinds have none: the face belongs to head_syn / head_anchor
                if is_gen_face:
                    mask_face = self.render_face_mask(asset, cam_param, render_shape)
                    r['img_face_init'] = self.render_face_img(asset, cam_param, render_shape, data['img'][i], mask_face, 'init')
                    r['mask_eye'] = self.render_eye_mask(asset, cam_param, render_shape)
                    with torch.no_grad():
                        mr['mask_eye'] = self.render_eye_mesh(smflix_vert, cam_param, render_shape).detach()

                # boundary
                if is_train:
                    with torch.no_grad():
                        mask_face = (self.render_face_mesh(smflix_vert, cam_param, render_shape, add_mouth_in=True) > 0.9).float()
                        r['boundary'] = self.get_boundary(asset, vert_neutral_pose+offset['mean_offset'], cam_param, render_shape, r['mask'], mask_face).detach()
                        r['boundary_refined'] = self.get_boundary(asset_refined, vert_neutral_pose+offset['mean_offset']+offset['mean_offset_offset'], cam_param, render_shape, r['mask_refined'], mask_face).detach()

                # part crops of the real anchors (frames whose split has them). the mask target (the SAM mask cropped to the
                # box) is built in the loss below
                for key in renders_patch:
                    if float(data['body_patch_valid'][key][i]) > 0:
                        cam_param_body = {k: v[i] for k,v in data['cam_param_body'][key].items()}
                        patch_shape = tuple(data['body_patch'][key][i].shape[1:])
                        bg = data['body_patch'][key][i]
                        mask = self.render_mask(asset, cam_param_body, patch_shape)
                        renders_patch[key]['mask'].append(mask)
                        renders_patch[key]['img'].append(self.render_patch_img(asset, cam_param_body, patch_shape, bg, mask))
                        with torch.no_grad():
                            mask_face = (self.render_face_mesh(smflix_vert, cam_param_body, patch_shape, add_mouth_in=True) > 0.9).float()
                            renders_patch[key]['boundary'].append(self.get_boundary(asset, vert_neutral_pose+offset['mean_offset'], cam_param_body, patch_shape, mask, mask_face).detach())
            for k, v in r.items():
                renders.setdefault(k, []).append(v)
            for k, v in mr.items():
                mesh_renders.setdefault(k, []).append(v)

        # aggregate assets and renders
        smflix_verts = {k: torch.stack(v) for k,v in smflix_verts.items()}
        assets = {k: torch.stack(v) for k,v in assets.items()}
        assets_refined = {k: torch.stack(v) for k,v in assets_refined.items()}
        offsets = {k: torch.stack(v) for k,v in offsets.items()}
        renders = {k: torch.stack(v) for k,v in renders.items()}
        mesh_renders = {k: torch.stack(v) for k,v in mesh_renders.items()}
        renders_patch = {key: {k: torch.stack(v) for k,v in r.items()} for key, r in renders_patch.items() if len(r['img']) > 0} # empty unless the batch has that patch

        if not is_train:
            out = {}
            out['img'] = renders['img']
            out['img_refined'] = renders['img_refined']
            out['mask'] = (renders['mask'] > 0.9).float()
            out['mask_refined'] = (renders['mask_refined'] > 0.9).float()
            out['normal'] = renders['normal']
            out['normal_refined'] = renders['normal_refined']
            out['depth'] = renders['depth']
            out['depth_refined'] = renders['depth_refined']
            out['mean_3d'] = assets['mean_3d']
            out['mean_3d_refined'] = assets_refined['mean_3d']
            out['smflix_vert'] = smflix_verts['lr']
            return out

        # loss functions
        loss = {}

        # head_anchor: the face-patch terms only
        if is_face_anchor:
            loss['patch_face'] = self.img_loss(renders['patch_face'], data['face_patch'], self.face_patch_mask(data['mask'], data['face_bbox'])) * 0.1 # LPIPS sees GT outside the GT person mask
            loss['patch_mask_face'] = torch.abs(renders['mask_patch_face'] - mesh_renders['mask_patch_face']) * 0.1
            if data['split'][0] == 'captured':
                # open-eye anchor only: patch_face_init renders the unwrapped captured texture, whose lid rows carry
                # open-eye colours, so matching it to a closed-eye image would push the geometry
                loss['patch_face_geo'] = torch.abs(renders['patch_face_init'] - data['face_patch']) * 0.1
            loss['mask_eye'] = torch.abs(renders['mask_eye'] - mesh_renders['mask_eye']) * 0.1
            if DEBUG_VIS and DEBUG_VIS_TAG:
                vis_img_loss(loss, renders, data)
            return loss

        # body kinds: the real anchors (body_anchor) and the generated body frames (body_syn)
        if is_body:
            is_captured = torch.FloatTensor([x == 'body_anchor' for x in data['kind']]).cuda()[:,None,None,None]
            is_generated = 1 - is_captured

        # image. the boundary band is down-weighted (x0.1)
        weight = renders['boundary']*0.1 + (1-renders['boundary'])
        renders['img_weight'] = weight.detach() # for vis_img_loss
        lpips_gt_mask = data['mask'] if (is_body and is_captured.sum() > 0) else None # real anchors: LPIPS sees GT outside the GT mask
        loss['img'] = self.img_loss(renders['img_w_bg'], data['img'], lpips_gt_mask) * weight
        if is_body and is_captured.sum() > 0:
            loss['img_albedo'] = self.img_loss(renders['img_w_albedo_bg'], data['albedo'], lpips_gt_mask) * weight * is_captured
        if is_gen_face:
            loss['img_refined'] = self.img_loss(renders['img_refined_w_bg'], data['img']) * weight * 0.1
        else:
            weight = weight * 0.1
            loss['img_refined'] = self.img_loss(renders['img_refined_w_bg'], data['img'], lpips_gt_mask) * weight
        if is_body and is_generated.sum() > 0:
            loss['img_aux_refined'] = self.img_loss(renders['img_aux_refined_w_bg'], data['img']) * is_generated
        if is_body and is_captured.sum() > 0:
            loss['img_boundary'] = self.img_loss(renders['img_w_bg_geo_detach']*renders['boundary'], renders['img_aux_w_bg'].detach()*renders['boundary']) * is_captured
            loss['img_boundary_refined'] = self.img_loss(renders['img_refined_w_bg_geo_detach']*renders['boundary_refined'], renders['img_aux_refined_w_bg'].detach()*renders['boundary_refined']) * is_captured

        # geometry. head_syn: depth / normal / seg at cfg.head_geo_weight (same as the real anchors)
        if is_gen_face:
            loss['geo'] = torch.abs(renders['mask'] - data['mask']) + self.geo_loss(renders['depth'], renders['normal'], renders['seg'], data['depth'], data['normal'], data['seg']) * cfg.head_geo_weight
            loss['geo_refined'] = torch.abs(renders['mask_refined'] - data['mask']) + self.geo_loss(renders['depth_refined'], renders['normal_refined'], renders['seg_refined'], data['depth'], data['normal'], data['seg']) * cfg.head_geo_weight
            loss['face_geo'] = torch.abs(renders['img_face_init'] - data['img'])
            loss['mask_eye'] = torch.abs(renders['mask_eye'] - mesh_renders['mask_eye'])
        else:
            weight = is_captured*0.1 + is_generated
            loss['geo'] = torch.abs(renders['mask'] - data['mask']) + self.geo_loss(renders['depth'], renders['normal'], renders['seg'], data['depth'], data['normal'], data['seg']) * weight
            loss['geo_refined'] = torch.abs(renders['mask_refined'] - data['mask']) + self.geo_loss(renders['depth_refined'], renders['normal_refined'], renders['seg_refined'], data['depth'], data['normal'], data['seg']) * weight
            loss['mask_hand'] = torch.abs(renders['mask_hand'] - mesh_renders['mask_hand']) * is_generated * 50

        # part crops of the real anchors: image + mask losses at cfg.body_patch_weight, the mask target = the SAM mask cropped to the box
        for key, r in renders_patch.items():
            weight = r['boundary']*0.1 + (1 - r['boundary'])
            x, y, w, h = [int(v) for v in data['body_bbox'][key][0]]
            mask_gt = F.interpolate(data['mask'][:,:,y:y+h,x:x+w], size=r['mask'].shape[2:], mode='nearest')
            self.patch_losses(loss, key, r, data['body_patch'][key], mask_gt, weight * cfg.body_patch_weight[key], cfg.body_patch_weight[key], mask_gt)
            renders['patch_' + key] = r['img'] # for vis_img_loss

        # geometry regularizers. head_syn: same formulas, restricted to the head Gaussians. no hand terms
        weight = torch.ones((1,smflix.vertex_num_upsampled,1)).float().cuda(); weight[:,self.persona.is_eye+self.persona.is_face_expr,:] = 50; weight[:,self.persona.is_hand+self.persona.is_expr_boundary,:] = 10; weight *= 100000;
        if is_gen_face:
            head = self.persona.is_head[None,:,None].float()
            weight = weight * head
        use_template = torch.zeros((1,smflix.vertex_num_upsampled,1)).float().cuda(); use_template[:,self.persona.is_hand+self.persona.is_eye+self.persona.is_face_expr,:] = 1
        loss['lap_mean'] = (self.lap_reg(vert_neutral_pose[None]+offsets['mean_offset'], vert_neutral_pose[None]) * use_template + self.lap_reg(vert_neutral_pose[None]+offsets['mean_offset'], None) * (1 - use_template)) * weight * 10
        loss['lap_mean_refined'] = self.lap_reg(assets_refined['mean_3d'], None) * (1 - use_template) * weight
        vertex_idx = smflix.lr_idx_to_hr_idx(torch.arange(smflix.vertex_num))
        if is_gen_face:
            head_low = head[:,vertex_idx,:]  # head mask on the base (not upsampled) mesh
            loss['lap_scale'] = ((self.lap_reg(assets['scale'], None) * head).sum(1) / head.sum() + (self.lap_reg_lr(assets['scale'][:,vertex_idx,:], None) * head_low).sum(1) / head_low.sum()) * 1000000
        else:
            loss['lap_scale'] = (self.lap_reg(assets['scale'], None).mean(1) + self.lap_reg_lr(assets['scale'][:,vertex_idx,:], None).mean(1)) * 1000000

        # rgb regularizers
        if is_gen_face:
            loss['lap_rgb'] = self.lap_reg(assets['rgb'], None) * head * 0.1
        else:
            loss['lap_rgb'] = self.lap_reg(assets['rgb'], None) * 0.1
            loss['hand_rgb_tv_reg'] = self.tv_reg(renders['img_hand'], (torch.cat((renders['mask_hand'][:,0,None].repeat(1,3,1,1), renders['mask_hand'][:,1,None].repeat(1,3,1,1)),1) > 0.9)) * 100
            loss['hand_rgb_reg'] = (assets['rgb'][:,self.persona.is_hand,:] - torch.sigmoid(self.persona.rgb_aux)[None,self.persona.is_hand,:].detach()) ** 2
        loss['mouth_in_rgb_reg'] = (assets['rgb'][:,self.persona.is_mouth_in,:] - assets['rgb'][:,self.persona.is_mouth_out,:].mean(1)[:,None,:].detach()) ** 2
        if DEBUG_VIS and DEBUG_VIS_TAG:
            vis_img_loss(loss, renders, data)
        return loss

def get_model(smflix_params):
    persona = PERSONA()
    with torch.no_grad():
        persona.init()

    if smflix_params is not None:
        smflix_param_dict = SMFLIXParamDict()
        with torch.no_grad():
            smflix_param_dict.init(smflix_params)
    else:
        smflix_param_dict = None

    model = Model(persona, smflix_param_dict)
    return model
