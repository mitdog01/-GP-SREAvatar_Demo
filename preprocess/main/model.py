import torch
import torch.nn as nn
import torch.nn.functional as F
from nets.loss import CoordLoss, PoseLoss, DepthLoss, PoseReg, FaceOffsetSymmetricReg, JointOffsetSymmetricReg
from nets.layer import rasterize_xy, render_vertex_texture
from utils.smflix import smflix
from pytorch3d.transforms import rotation_6d_to_matrix, matrix_to_axis_angle
import copy
import math
from config import cfg

class Model_w_id_opt(nn.Module):
    def __init__(self):
        super(Model_w_id_opt, self).__init__()
        self.smplx_layer = copy.deepcopy(smflix.layer).cuda()
        self.coord_loss = CoordLoss()
        self.pose_loss = PoseLoss()
        self.depth_loss = DepthLoss()
        self.pose_reg = PoseReg()
        self.face_offset_sym_reg = FaceOffsetSymmetricReg()
        self.joint_offset_sym_reg = JointOffsetSymmetricReg()

    def process_input_smplx_param(self, smplx_param):
        out = {}

        # rotation 6d -> axis angle
        for key in ['root_pose', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'lhand_pose', 'rhand_pose']:
            out[key] = matrix_to_axis_angle(rotation_6d_to_matrix(smplx_param[key]))

        # others
        out['trans'] = smplx_param['trans']
        out['expr'] = smplx_param['expr']
        out['eyelid'] = smplx_param['eyelid']
        out['shape'] = smplx_param['shape']
        out['face_offset'] = smplx_param['face_offset']
        out['joint_offset'] = smplx_param['joint_offset']
        out['betas_head'] = smplx_param['betas_head']
        out['betas_head_init'] = smplx_param['betas_head_init']
        return out

    def get_smplx_coord(self, smplx_param, cam_param, use_pose=True, use_expr=True, use_face_offset=True, use_joint_offset=True, root_rel=False):
        batch_size = smplx_param['root_pose'].shape[0]
       
        if use_pose:
            root_pose = smplx_param['root_pose']
            body_pose = smplx_param['body_pose']
            jaw_pose = smplx_param['jaw_pose']
            leye_pose = smplx_param['leye_pose']
            reye_pose = smplx_param['reye_pose']
            lhand_pose = smplx_param['lhand_pose']
            rhand_pose = smplx_param['rhand_pose']
        else:
            root_pose = torch.zeros_like(smplx_param['root_pose'])
            body_pose = torch.zeros_like(smplx_param['body_pose'])
            jaw_pose = torch.zeros_like(smplx_param['jaw_pose'])
            leye_pose = torch.zeros_like(smplx_param['leye_pose'])
            reye_pose = torch.zeros_like(smplx_param['reye_pose'])
            lhand_pose = torch.zeros_like(smplx_param['lhand_pose'])
            rhand_pose = torch.zeros_like(smplx_param['rhand_pose'])
        
        if use_expr:
            expr = smplx_param['expr']
            eyelid = smplx_param['eyelid'] # a face blend shape like expr, so it follows use_expr
        else:
            expr = torch.zeros_like(smplx_param['expr'])
            eyelid = torch.zeros_like(smplx_param['eyelid'])

        if use_face_offset:
            face_offset = smflix.get_face_offset(smplx_param['face_offset'])
        else:
            face_offset = None
 
        if use_joint_offset:
            joint_offset = smflix.get_joint_offset(smplx_param['joint_offset'])
        else:
            joint_offset = None
       
        output = self.smplx_layer(global_orient=root_pose, body_pose=body_pose, jaw_pose=jaw_pose, leye_pose=leye_pose, reye_pose=reye_pose, left_hand_pose=lhand_pose, right_hand_pose=rhand_pose, expression=expr, eyelid=eyelid, betas=smplx_param['shape'], betas_head=smplx_param['betas_head'], face_offset=face_offset, joint_offset=joint_offset)

        # camera-centered 3D coordinate
        mesh_cam = output.vertices
        kpt_cam = output.joints[:,smflix.kpt['idx'],:]
        root_cam = kpt_cam[:,smflix.kpt['root_idx'],:]
        mesh_cam = mesh_cam - root_cam[:,None,:] + smplx_param['trans'][:,None,:]
        kpt_cam = kpt_cam - root_cam[:,None,:] + smplx_param['trans'][:,None,:]
        
        # project to the 2D space
        if cam_param is not None:
            x = kpt_cam[:,:,0] / kpt_cam[:,:,2] * cam_param['focal'][:,None,0] + cam_param['princpt'][:,None,0]
            y = kpt_cam[:,:,1] / kpt_cam[:,:,2] * cam_param['focal'][:,None,1] + cam_param['princpt'][:,None,1]
            kpt_proj = torch.stack((x,y),2)

        if root_rel:
            mesh_cam = mesh_cam - smplx_param['trans'][:,None,:]
            kpt_cam = kpt_cam - smplx_param['trans'][:,None,:]

        if cam_param is not None:
            return mesh_cam, kpt_cam, root_cam, kpt_proj
        else:
             return mesh_cam, kpt_cam, root_cam

    def check_face_visibility(self, face_mesh, leye, reye):
        center = face_mesh.mean(1)
        eye = (leye + reye)/2.

        eye_vec = eye - center
        cam_vec = center - 0

        eye_vec = F.normalize(torch.stack((eye_vec[:,0], eye_vec[:,2]),1), p=2, dim=1)
        cam_vec = F.normalize(torch.stack((cam_vec[:,0], cam_vec[:,2]),1), p=2, dim=1)

        dot_prod = torch.sum(eye_vec * cam_vec, 1)
        face_valid = dot_prod < math.cos(math.pi/4*3)
        return face_valid

    def get_smplx_full_pose(self, smplx_param):
        pose = torch.cat((smplx_param['root_pose'][:,None,:], smplx_param['body_pose'], smplx_param['jaw_pose'][:,None,:], smplx_param['leye_pose'][:,None,:], smplx_param['reye_pose'][:,None,:], smplx_param['lhand_pose'], smplx_param['rhand_pose']),1) # follow smflix.joint['name']
        return pose
 
    def forward(self, smplx_inputs, data, return_output):
        smplx_inputs = self.process_input_smplx_param(smplx_inputs)
        batch_size = smplx_inputs['root_pose'].shape[0]

        # get coordinates from optimizable parameters
        smplx_mesh_cam, smplx_kpt_cam, smplx_root_cam, smplx_kpt_proj = self.get_smplx_coord(smplx_inputs, data['cam_param_kpt'])
        smplx_mesh_cam_wo_fo, smplx_kpt_cam_wo_fo, smplx_root_cam_wo_fo, smplx_kpt_proj_wo_fo = self.get_smplx_coord(smplx_inputs, data['cam_param_kpt'], use_face_offset=False)

        # get coordinates from zero pose
        smplx_mesh_wo_pose_wo_expr, _, _ = self.get_smplx_coord(smplx_inputs, cam_param=None, use_pose=False, use_expr=False, root_rel=True)

        with torch.no_grad():
            # get coordinates from the initial pose with the current identity. build a separate dict so that
            # data['smplx_param'] keeps the values loaded from disk, which the priors below compare against
            init_param = dict(data['smplx_param'])
            init_param['shape'] = smplx_inputs['shape'].clone().detach()
            init_param['expr'] = smplx_inputs['expr'].clone().detach()
            init_param['trans'] = smplx_inputs['trans'].clone().detach()
            init_param['joint_offset'] = smplx_inputs['joint_offset'].clone().detach()
            init_param['betas_head'] = smplx_inputs['betas_head'].clone().detach()
            smplx_mesh_cam_init, smplx_kpt_cam_init, _, _ = self.get_smplx_coord(init_param, data['cam_param_kpt'], use_face_offset=False)

            # check face visibility
            face_valid = self.check_face_visibility(smplx_mesh_cam_init[:,smflix.face_vertex_idx,:], smplx_kpt_cam_init[:,smflix.kpt['name'].index('L_Eye'),:], smplx_kpt_cam_init[:,smflix.kpt['name'].index('R_Eye'),:])

        # loss functions
        loss = {}
        weight = torch.ones_like(smplx_kpt_proj)
        weight[:,[i for i in range(smflix.kpt['num']) if 'Face' in smflix.kpt['name'][i]],:] = 0
        weight[face_valid,:,:] = 1 # do not use 2D loss if face is not visible
        weight[:,smflix.kpt['name'].index('R_Eye'),:] *= 10
        weight[:,smflix.kpt['name'].index('L_Eye'),:] *= 10
        weight[:,[smflix.kpt['name'].index(name) for name in ['Face_' + str(i) for i in range(52,69)]],:] *= 0.1
        loss['smflix_kpt_proj_wo_fo'] = self.coord_loss(smplx_kpt_proj_wo_fo, data['kpt_img'], data['kpt_valid'], smplx_kpt_cam.detach()) * weight
        if cfg.use_depthmap_loss:
            # rasterize depth map and compute depthmap loss. the face gets its own term because the 2D
            # keypoints do not constrain the out-of-plane face structure at all, and DepthLoss normalizes
            # over the whole valid region, which buries the face in the full-body term
            fragments = rasterize_xy(smplx_mesh_cam_wo_fo, smflix.face, data['cam_param_depth'], cfg.depth_render_shape)
            is_face = torch.zeros((smflix.vertex_num)).index_fill(0, torch.LongTensor(smflix.face_vertex_idx), 1.0).cuda()[None,:].repeat(batch_size,1)
            face_mask = render_vertex_texture(fragments, is_face, smflix.face).detach()
            smplx_depth = fragments.zbuf[:,None,:,:,0]
            loss['smflix_depth'] = self.depth_loss(smplx_depth, data['depth']) * 0.01
            loss['smflix_face_depth'] = self.depth_loss(smplx_depth*face_mask, data['depth']*face_mask) * 0.01
        loss['smflix_shape_reg'] = smplx_inputs['shape'] ** 2 * 0.01
        loss['smflix_mesh'] = torch.abs((smplx_mesh_cam_wo_fo - smplx_kpt_cam_wo_fo[:,smflix.kpt['root_idx'],None,:]) - \
                                        (smplx_mesh_cam_init - smplx_kpt_cam_init[:,smflix.kpt['root_idx'],None,:])) * 0.1
        smplx_input_pose = self.get_smplx_full_pose(smplx_inputs)
        smplx_init_pose = self.get_smplx_full_pose(data['smplx_param'])
        loss['smflix_pose'] = self.pose_loss(smplx_input_pose, smplx_init_pose) * 0.1
        loss['smflix_pose_reg'] = self.pose_reg(smplx_input_pose)

        # head shape and expression are not part of get_smplx_full_pose, so they are anchored separately
        loss['smflix_head_shape'] = (smplx_inputs['betas_head'] - smplx_inputs['betas_head_init']) ** 2 * 0.01
        loss['smflix_expr'] = (smplx_inputs['expr'] - data['smplx_param']['expr']) ** 2 * 0.01

        is_neck = torch.zeros((1,len(smflix.face_vertex_idx),1)).float().cuda()
        is_neck[:,smflix.layer.lbs_weights[smflix.face_vertex_idx].argmax(1)==smflix.joint['name'].index('Neck'),:] = 1
        loss['face_offset_reg'] = smplx_inputs['face_offset'] ** 2 * is_neck * 1000
        weight = torch.ones((1,smflix.joint['num'],1)).float().cuda()
        loss['joint_offset_reg'] = smplx_inputs['joint_offset'] ** 2 * 100 * weight
        loss['face_offset_sym_reg'] = self.face_offset_sym_reg(smplx_inputs['face_offset'])
        loss['joint_offset_sym_reg'] = self.joint_offset_sym_reg(smplx_inputs['joint_offset'])
        
        if not return_output:
            return loss, None
        else:
            # for the visualization
            smplx_mesh_cam_wo_jo, _, _ = self.get_smplx_coord(smplx_inputs, cam_param=None, use_joint_offset=False)
            smplx_mesh_wo_pose_wo_expr_wo_fo, _, _ = self.get_smplx_coord(smplx_inputs, cam_param=None, use_pose=False, use_expr=False, use_face_offset=False, root_rel=True)

            # outputs
            out = {}
            out['smplx_mesh_cam'] = smplx_mesh_cam
            out['smplx_kpt_cam'] = smplx_kpt_cam # per-epoch keypoint check in fit_w_id_opt.py
            out['smplx_mesh_cam_wo_jo'] = smplx_mesh_cam_wo_jo
            out['smplx_mesh_cam_wo_fo'] = smplx_mesh_cam_wo_fo
            out['smplx_trans'] = smplx_inputs['trans'] - smplx_root_cam
            out['smplx_mesh_wo_pose_wo_expr'] = smplx_mesh_wo_pose_wo_expr
            out['smplx_mesh_wo_pose_wo_expr_wo_fo'] = smplx_mesh_wo_pose_wo_expr_wo_fo
            return loss, out
 
class Model_wo_id_opt(nn.Module):
    def __init__(self):
        super(Model_wo_id_opt, self).__init__()
        self.smplx_layer = copy.deepcopy(smflix.layer).cuda()
        self.coord_loss = CoordLoss()
        self.pose_loss = PoseLoss()
        self.depth_loss = DepthLoss()
        self.pose_reg = PoseReg()
        if cfg.use_face3d_loss:
            self.register_buffer('face3d_vert_idx', smflix.layer.flame_ids[torch.LongTensor(cfg.face3d_vert_idx)])

    check_face_visibility = Model_w_id_opt.check_face_visibility

    def process_input_smplx_param(self, smplx_param):
        out = {}

        # rotation 6d -> axis angle
        for key in ['root_pose', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'lhand_pose', 'rhand_pose']:
            out[key] = matrix_to_axis_angle(rotation_6d_to_matrix(smplx_param[key]))

        # others
        out['trans'] = smplx_param['trans']
        out['expr'] = smplx_param['expr']
        out['eyelid'] = smplx_param['eyelid']
        out['shape'] = smplx_param['shape']
        out['face_offset'] = smplx_param['face_offset']
        out['joint_offset'] = smplx_param['joint_offset']
        out['betas_head'] = smplx_param['betas_head']
        out['betas_head_init'] = smplx_param['betas_head_init']
        return out

    def get_smplx_coord(self, smplx_param, cam_param, use_pose=True, use_expr=True, use_face_offset=True, use_joint_offset=True, root_rel=False):
        batch_size = smplx_param['root_pose'].shape[0]
       
        if use_pose:
            root_pose = smplx_param['root_pose']
            body_pose = smplx_param['body_pose']
            jaw_pose = smplx_param['jaw_pose']
            leye_pose = smplx_param['leye_pose']
            reye_pose = smplx_param['reye_pose']
            lhand_pose = smplx_param['lhand_pose']
            rhand_pose = smplx_param['rhand_pose']
        else:
            root_pose = torch.zeros_like(smplx_param['root_pose'])
            body_pose = torch.zeros_like(smplx_param['body_pose'])
            jaw_pose = torch.zeros_like(smplx_param['jaw_pose'])
            leye_pose = torch.zeros_like(smplx_param['leye_pose'])
            reye_pose = torch.zeros_like(smplx_param['reye_pose'])
            lhand_pose = torch.zeros_like(smplx_param['lhand_pose'])
            rhand_pose = torch.zeros_like(smplx_param['rhand_pose'])
        
        if use_expr:
            expr = smplx_param['expr']
            eyelid = smplx_param['eyelid'] # a face blend shape like expr, so it follows use_expr
        else:
            expr = torch.zeros_like(smplx_param['expr'])
            eyelid = torch.zeros_like(smplx_param['eyelid'])

        if use_face_offset:
            face_offset = smflix.get_face_offset(smplx_param['face_offset'])
        else:
            face_offset = None
 
        if use_joint_offset:
            joint_offset = smflix.get_joint_offset(smplx_param['joint_offset'])
        else:
            joint_offset = None
       
        output = self.smplx_layer(global_orient=root_pose, body_pose=body_pose, jaw_pose=jaw_pose, leye_pose=leye_pose, reye_pose=reye_pose, left_hand_pose=lhand_pose, right_hand_pose=rhand_pose, expression=expr, eyelid=eyelid, betas=smplx_param['shape'], betas_head=smplx_param['betas_head'], face_offset=face_offset, joint_offset=joint_offset)
        # camera-centered 3D coordinate
        mesh_cam = output.vertices
        kpt_cam = output.joints[:,smflix.kpt['idx'],:]
        root_cam = kpt_cam[:,smflix.kpt['root_idx'],:]
        mesh_cam = mesh_cam - root_cam[:,None,:] + smplx_param['trans'][:,None,:]
        kpt_cam = kpt_cam - root_cam[:,None,:] + smplx_param['trans'][:,None,:]
        
        # project to the 2D space
        if cam_param is not None:
            x = kpt_cam[:,:,0] / kpt_cam[:,:,2] * cam_param['focal'][:,None,0] + cam_param['princpt'][:,None,0]
            y = kpt_cam[:,:,1] / kpt_cam[:,:,2] * cam_param['focal'][:,None,1] + cam_param['princpt'][:,None,1]
            kpt_proj = torch.stack((x,y),2)

        if root_rel:
            mesh_cam = mesh_cam - smplx_param['trans'][:,None,:]
            kpt_cam = kpt_cam - smplx_param['trans'][:,None,:]

        if cam_param is not None:
            return mesh_cam, kpt_cam, root_cam, kpt_proj
        else:
             return mesh_cam, kpt_cam, root_cam

    def get_smplx_full_pose(self, smplx_param):
        pose = torch.cat((smplx_param['root_pose'][:,None,:], smplx_param['body_pose'], smplx_param['jaw_pose'][:,None,:], smplx_param['leye_pose'][:,None,:], smplx_param['reye_pose'][:,None,:], smplx_param['lhand_pose'], smplx_param['rhand_pose']),1) # follow smflix.joint['name']
        return pose
 
    def forward(self, smplx_inputs, data, return_output):
        smplx_inputs = self.process_input_smplx_param(smplx_inputs) 
       
        # get coordinates from optimizable parameters
        smplx_mesh_cam, smplx_kpt_cam, smplx_root_cam, smplx_kpt_proj = self.get_smplx_coord(smplx_inputs, data['cam_param_kpt'])
        
        with torch.no_grad():
            # get coordinates from the initial pose with the current identity. build a separate dict so that
            # data['smplx_param'] keeps the values loaded from disk, which the priors below compare against
            init_param = dict(data['smplx_param'])
            init_param['shape'] = smplx_inputs['shape'].clone().detach()
            init_param['expr'] = smplx_inputs['expr'].clone().detach()
            init_param['trans'] = smplx_inputs['trans'].clone().detach()
            init_param['joint_offset'] = smplx_inputs['joint_offset'].clone().detach()
            init_param['betas_head'] = smplx_inputs['betas_head'].clone().detach()
            smplx_mesh_cam_init, smplx_kpt_cam_init, _, _ = self.get_smplx_coord(init_param, data['cam_param_kpt'], use_face_offset=False)
            face_valid = self.check_face_visibility(smplx_mesh_cam_init[:,smflix.face_vertex_idx,:], smplx_kpt_cam_init[:,smflix.kpt['name'].index('L_Eye'),:], smplx_kpt_cam_init[:,smflix.kpt['name'].index('R_Eye'),:])

        # loss functions
        loss = {}
        weight = torch.ones_like(smplx_kpt_proj)
        # the 2D detector hallucinates the face (nose, eyes, 68 landmarks) on the back of the head with scores
        # above the kpt_valid threshold, and the head yaw flips ~35 deg frame to frame chasing them. drop them
        # when the initial pose has the face turned away; the ears are real from behind, so they stay.
        # a face crop (--face_only) is supervised by RealDenseFace instead, so it is left as it was
        if not cfg.use_face3d_loss:
            face_kpt_idx = [i for i in smflix.kpt['part_idx']['face'] if smflix.kpt['name'][i] not in ('Neck', 'L_Ear', 'R_Ear')]
            weight[:,face_kpt_idx,:] *= face_valid[:,None,None].float()
        if cfg.use_face3d_loss:
            weight[:,[smflix.kpt['name'].index('L_Eye'), smflix.kpt['name'].index('R_Eye')],:] = 0
        loss['smflix_kpt_proj'] = self.coord_loss(smplx_kpt_proj, data['kpt_img'], data['kpt_valid'], smplx_kpt_cam.detach()) * weight
        if cfg.use_depthmap_loss:
            # rasterize depth map and compute depthmap loss
            depth = rasterize_xy(smplx_mesh_cam, smflix.face, data['cam_param_depth'], cfg.depth_render_shape).zbuf[:,None,:,:,0]
            loss['depth'] = self.depth_loss(depth, data['depth']) * 0.01
        loss['smflix_mesh'] = torch.abs((smplx_mesh_cam - smplx_kpt_cam[:,smflix.kpt['root_idx'],None,:]) - \
                                        (smplx_mesh_cam_init - smplx_kpt_cam_init[:,smflix.kpt['root_idx'],None,:])) * 0.1
        smplx_input_pose = self.get_smplx_full_pose(smplx_inputs)
        smplx_init_pose = self.get_smplx_full_pose(data['smplx_param'])
        loss['smflix_pose'] = self.pose_loss(smplx_input_pose, smplx_init_pose) * 0.1
        loss['smflix_pose_reg'] = self.pose_reg(smplx_input_pose)
        loss['smflix_expr'] = (smplx_inputs['expr'] - data['smplx_param']['expr']) ** 2 * 0.01
        loss['smflix_head_shape'] = (smplx_inputs['betas_head'] - smplx_inputs['betas_head_init']) ** 2 * 0.01

        # RealDenseFace 3D face targets: pixels for x/y, head-relative camera depth for z
        if cfg.use_face3d_loss:
            face_cam = smplx_mesh_cam[:,self.face3d_vert_idx,:]
            focal, princpt = data['cam_param_kpt']['focal'], data['cam_param_kpt']['princpt']
            x = face_cam[:,:,0] / face_cam[:,:,2] * focal[:,None,0] + princpt[:,None,0]
            y = face_cam[:,:,1] / face_cam[:,:,2] * focal[:,None,1] + princpt[:,None,1]
            head_z = smplx_kpt_cam[:,[smflix.kpt['name'].index('L_Eye'), smflix.kpt['name'].index('R_Eye')],2].mean(1)[:,None]
            # metres -> kpt_proj_shape units, so both terms take the same weight
            z_scale = (focal.mean(1)[:,None] / head_z).detach()
            loss['smflix_face3d_xy'] = torch.abs(torch.stack((x,y),2) - data['face3d_uv']) * cfg.face3d_weight
            loss['smflix_face3d_z'] = torch.abs((face_cam[:,:,2] - head_z) - data['face3d_z']) * z_scale * cfg.face3d_weight

        if not return_output:
            return loss, None
        else:
            # for the visualization
            smplx_mesh_wo_pose_wo_expr_wo_fo, _, _ = self.get_smplx_coord(smplx_inputs, cam_param=None, use_pose=False, use_expr=False, use_face_offset=False, root_rel=True)

            # outputs
            out = {}
            out['smplx_mesh_cam'] = smplx_mesh_cam
            out['smplx_trans'] = smplx_inputs['trans'] - smplx_root_cam
            return loss, out

def get_model(id_opt):
    if id_opt:
        model = Model_w_id_opt()
    else:
        model = Model_wo_id_opt()
    return model

