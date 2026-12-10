import os
import numpy as np
import torch
import torch.utils.data
import cv2
import os.path as osp
from glob import glob
from config import cfg
from utils.smflix import smflix
from utils.preprocessing import load_img
import json

class Dataset(torch.utils.data.Dataset):
    def __init__(self, transform, data_split):
        self.data_split = data_split
        self.root_path = osp.join('..', 'data', 'subjects', cfg.subject_id)
        self.transform = transform
        self.bad_bbox_warned = set()  # part crops whose box leaves the image, reported once each
        # kept on the dataset: spawned DataLoader workers (Windows) get a fresh cfg without set_args
        self.is_train = cfg.is_train
        self.body_patch_dirs = cfg.body_patch_dirs
        self.parts_patch_dir = cfg.parts_patch_dir
        self.smflix_params, self.frame_idx_list = self.load_data()
        self.load_id_info()

    def load_data(self):
        # define splits
        if cfg.is_train:
            # head pass (face frames + the open / closed face-patch anchors) and body pass (body frames +
            # every real split as a full-image anchor with its part crops), mixed in one epoch
            split_list = list(cfg.head_splits) + list(cfg.body_splits) + [s for s in cfg.real_splits if s not in cfg.head_splits]
            if 'captured' not in split_list:
                split_list.append('captured')
            for split in split_list:
                assert osp.isdir(osp.join(self.root_path, split)), 'no ' + split + ' split under ' + self.root_path
            if cfg.head_anchor_ratio > 0 and cfg.head_anchor_closed_frac > 0:
                closed_dir = osp.join(self.root_path, 'captured', 'face_patches_closed')
                assert osp.isfile(osp.join(closed_dir, 'images', '0.png')) and osp.isfile(osp.join(closed_dir, 'eyelid_closed.json')), 'no closed-eye anchor under ' + closed_dir
                split_list.append('captured_closed')
        else: # test.py
            split_list = ['captured', 'generated_3', 'generated_7']

        # load data
        smflix_params, frame_idx_list = {}, {}
        for split in split_list:
            if split == 'captured_closed':
                continue  # derived from 'captured' below
            # smflix parameters. the preprocess package still writes them under 'smplx_optimized/smplx_params'
            smflix_params[split] = {}
            smflix_param_path_list = glob(osp.join(self.root_path, split, 'smplx_optimized', 'smplx_params', '*.json'))
            for smflix_param_path in smflix_param_path_list:
                file_name = osp.basename(smflix_param_path) # Windows glob returns '\' paths
                frame_idx = int(file_name[:-5])
                with open(smflix_param_path) as f:
                    smflix_params[split][frame_idx] = {k: torch.FloatTensor(v) for k,v in json.load(f).items()}
                # subjects fitted before the SMFLIX preprocess have no eyelid parameter. keep the eyes open.
                smflix_params[split][frame_idx].setdefault('eyelid', torch.zeros((2)).float())

            # frame indices
            frame_idx_list[split] = []
            if 'generated' in split:
                with open(osp.join(self.root_path, split, 'frame_idx_list.txt')) as f:
                    frame_idx_list[split] += sorted([int(x) for x in f.readlines() if int(x) in smflix_params[split]])
                if cfg.is_train:  # the head pass and the body pass subsample their own splits
                    stride = cfg.head_frame_interval if 'generated_face' in split else cfg.body_frame_interval
                    frame_idx_list[split] = frame_idx_list[split][::stride]
            else:
                frame_idx_list[split] += sorted([int(x) for x in smflix_params[split].keys()])

        if 'captured_closed' in split_list:
            # identical to captured frame 0 except the eyelid, which comes from the closed-eye fit.
            # cloned so the two SMFLIXParamDict entries never share storage
            with open(osp.join(self.root_path, 'captured', 'face_patches_closed', 'eyelid_closed.json')) as f:
                eyelid_closed = torch.FloatTensor(json.load(f)['eyelid'])
            smflix_params['captured_closed'] = {0: {k: v.clone() for k, v in smflix_params['captured'][0].items()}}
            smflix_params['captured_closed'][0]['eyelid'] = eyelid_closed
            frame_idx_list['captured_closed'] = [0]

        if self.data_split == 'train':
            # every item carries its kind and the model routes on it: head_syn = the face frames, head_anchor = the
            # open / closed face patches repeated to 1:1 with them, body_syn = the body frames, body_anchor = the real
            # splits repeated to 1:1 with them
            face_num = sum(len(frame_idx_list[s]) for s in frame_idx_list if 'generated_face' in s)
            body_num = sum(len(frame_idx_list[s]) for s in cfg.body_splits)
            anchor_num = int(face_num * cfg.head_anchor_ratio)
            closed_num = int(anchor_num * cfg.head_anchor_closed_frac) if 'captured_closed' in frame_idx_list else 0
            items = [{'split': s, 'frame_idx': x, 'kind': 'head_syn'} for s in frame_idx_list if 'generated_face' in s for x in frame_idx_list[s]]
            items += [{'split': 'captured', 'frame_idx': frame_idx_list['captured'][0], 'kind': 'head_anchor'}] * (anchor_num - closed_num)
            items += [{'split': 'captured_closed', 'frame_idx': 0, 'kind': 'head_anchor'}] * closed_num
            items += [{'split': s, 'frame_idx': x, 'kind': 'body_syn'} for s in cfg.body_splits for x in frame_idx_list[s]]
            real_num = int(body_num * cfg.body_anchor_ratio) // max(len(cfg.real_splits), 1)
            items += [{'split': s, 'frame_idx': frame_idx_list[s][0], 'kind': 'body_anchor'} for s in cfg.real_splits for _ in range(real_num)]
            return smflix_params, items

        frame_idx_list = [{'split': split, 'frame_idx': frame_idx} for split in frame_idx_list.keys() for frame_idx in frame_idx_list[split]]
        return smflix_params, frame_idx_list

    def load_id_info(self):
        ## load ID parameters (written by preprocess/main/fit_w_id_opt.py)
        with open(osp.join(self.root_path, 'captured', 'smplx_optimized', 'shape_param.json')) as f:
            shape_param = torch.FloatTensor(json.load(f)).cuda()
        with open(osp.join(self.root_path, 'captured', 'smplx_optimized', 'face_offset.json')) as f:
            face_offset = torch.FloatTensor(json.load(f)).cuda()
        with open(osp.join(self.root_path, 'captured', 'smplx_optimized', 'joint_offset.json')) as f:
            joint_offset = torch.FloatTensor(json.load(f)).cuda()
        with open(osp.join(self.root_path, 'captured', 'smplx_optimized', 'betas_head.json')) as f:
            betas_head = torch.FloatTensor(json.load(f)).cuda().view(-1) # SMFLIX head shape (FLAME betas)
        smflix.set_id_info(shape_param, face_offset, joint_offset, betas_head)

        ## load unwrapped texture (smflix uv layout)
        # from 'captured' images
        texture_path = osp.join(self.root_path, 'captured', 'smplx_optimized', 'smplx_texture_inpaint.png')
        texture_cap = torch.FloatTensor(cv2.imread(texture_path)[:,:,::-1].copy().transpose(2,0,1).astype(np.float32)/255)
        seg_path = osp.join(self.root_path, 'captured', 'smplx_optimized', 'smplx_seg_inpaint.png')
        seg_cap = torch.FloatTensor(cv2.imread(seg_path)[:,:,::-1].copy().transpose(2,0,1).astype(np.float32)/255)
        mask_path = osp.join(self.root_path, 'captured', 'smplx_optimized', 'smplx_texture_mask.png')
        mask_cap = torch.FloatTensor((cv2.imread(mask_path) > 0)[:,:,0,None].transpose(2,0,1).astype(np.float32))

        # from 'generated' images: generated_3, or else the first generated split that carries an unwrapped texture
        gen_split = 'generated_3'
        if not osp.isfile(osp.join(self.root_path, gen_split, 'smplx_optimized', 'smplx_texture_inpaint.png')):
            candidates = sorted(x for x in os.listdir(self.root_path) if x.startswith('generated')
                                and osp.isfile(osp.join(self.root_path, x, 'smplx_optimized', 'smplx_texture_inpaint.png')))
            assert candidates, 'no generated split with an unwrapped texture under ' + self.root_path + ' (run unwrap.py on one)'
            gen_split = candidates[0]
        texture_path = osp.join(self.root_path, gen_split, 'smplx_optimized', 'smplx_texture_inpaint.png')
        texture_gen = torch.FloatTensor(cv2.imread(texture_path)[:,:,::-1].copy().transpose(2,0,1).astype(np.float32)/255)
        seg_path = osp.join(self.root_path, gen_split, 'smplx_optimized', 'smplx_seg_inpaint.png')
        seg_gen = torch.FloatTensor(cv2.imread(seg_path)[:,:,::-1].copy().transpose(2,0,1).astype(np.float32)/255)
        mask_path = osp.join(self.root_path, gen_split, 'smplx_optimized', 'smplx_texture_mask.png')
        mask_gen = torch.FloatTensor((cv2.imread(mask_path) > 0)[:,:,0,None].transpose(2,0,1).astype(np.float32))

        # combine (prioritize texture from 'captured' images)
        texture = texture_cap * mask_cap + texture_gen * (1 - mask_cap)
        smflix.set_texture(texture, texture_gen, seg_gen)
        # the initial texture as an image: captured | captured mask | generated | combined (what rgb starts from)
        os.makedirs(osp.join(cfg.model_dir, 'debug_vis'), exist_ok=True)
        to_bgr = lambda x: (x.expand(3,-1,-1).numpy().transpose(1,2,0)[:,:,::-1]*255).astype(np.uint8)
        cv2.imwrite(osp.join(cfg.model_dir, 'debug_vis', 'init_texture.png'), np.concatenate([to_bgr(texture_cap), to_bgr(mask_cap), to_bgr(texture_gen), to_bgr(texture)], 1))

    def __len__(self):
        return len(self.frame_idx_list)

    def __getitem__(self, idx):
        split, frame_idx = self.frame_idx_list[idx]['split'], self.frame_idx_list[idx]['frame_idx']
        # the closed-eye anchor has no directory of its own: everything is read from 'captured'
        # and only the face patch is swapped. data['split'] keeps the real name so the model and the param dict can tell them apart
        read_split = 'captured' if split == 'captured_closed' else split
        kind = self.frame_idx_list[idx].get('kind', '')  # head_syn / head_anchor / body_syn / body_anchor ('' in test.py)

        # load image
        img_path = osp.join(self.root_path, read_split, 'images', str(frame_idx) + '.png')
        img = load_img(img_path)
        img = self.transform(img.astype(np.float32))/255.

        # load mask
        mask_path = osp.join(self.root_path, read_split, 'masks', str(frame_idx) + '.png')
        mask = cv2.imread(mask_path)[:,:,0,None] / 255.
        mask = self.transform((mask > 0.5).astype(np.float32))

        # load albedo
        if read_split in ('captured', 'captured_sr'):  # captured_sr has its own image_intrinsics / face_patches
            albedo_path = osp.join(self.root_path, read_split, 'image_intrinsics', str(frame_idx) + '_albedo.png')
            albedo = load_img(albedo_path)
            albedo = self.transform(albedo.astype(np.float32))/255.
        else:
            albedo = torch.ones_like(img)

        # load face image and albedo
        if read_split in ('captured', 'captured_sr'):
            # image. the closed-eye anchor is the same crop, generated by preprocess/tools/run_closed_anchor.py
            patch_dir = 'face_patches_closed' if split == 'captured_closed' else 'face_patches'
            face_patch_path = osp.join(self.root_path, read_split, patch_dir, 'images', str(frame_idx) + '.png')
            face_patch = load_img(face_patch_path)
            face_height, face_width, _ = face_patch.shape
            assert (face_height,face_width) == cfg.face_patch_shape
            face_patch = self.transform(face_patch.astype(np.float32))/255.
            # bbox
            face_bbox_path = osp.join(self.root_path, read_split, 'face_patches', 'bbox', str(frame_idx) + '.json')
            with open(face_bbox_path) as f:
                face_bbox = np.array(json.load(f), dtype=np.float32) # xywh
        else:
            face_patch = torch.ones((3, cfg.face_patch_shape[0], cfg.face_patch_shape[1])).float()
            face_bbox = np.array([0,0,1,1], dtype=np.float32)

        # load depth
        depth_path = osp.join(self.root_path, read_split, 'depths', str(frame_idx) + '.npy')
        depth = np.load(depth_path)[:,:,None]
        depth_mask = np.load(depth_path[:-4] + '_mask.npy')[:,:,None]
        depth = (depth * depth_mask).transpose(2,0,1) # 1, img_height, img_width

        # load normal
        normal_path = osp.join(self.root_path, read_split, 'normals', str(frame_idx) + '.npy')
        normal = np.load(normal_path) # [-1,1]
        normal = (normal + 1)/2. # [0,1]
        normal_mask = np.load(normal_path[:-4] + '_mask.npy')[:,:,None]
        normal = (normal * normal_mask).transpose(2,0,1) # 3, img_height, img_width

        # load segmentation
        seg_path = osp.join(self.root_path, read_split, 'segs', str(frame_idx) + '.png')
        seg = load_img(seg_path)
        seg = self.transform(seg.astype(np.float32))/255.
        seg_mask = torch.FloatTensor(np.load(seg_path[:-4] + '.npy'))[None,:,:]
        seg = seg*seg_mask

        # load camera parameter
        cam_param_path = osp.join(self.root_path, read_split, 'cam_params', str(frame_idx) + '.json')
        with open(cam_param_path) as f:
            cam_param = {k: np.array(v, dtype=np.float32) for k,v in json.load(f).items()}
        cam_param_face = {'R': cam_param['R'], 't': cam_param['t'], \
                        'focal': np.array([cam_param['focal'][0]/face_bbox[2]*cfg.face_patch_shape[1], cam_param['focal'][1]/face_bbox[3]*cfg.face_patch_shape[0]], dtype=np.float32),
                        'princpt': np.array([(cam_param['princpt'][0]-face_bbox[0])/face_bbox[2]*cfg.face_patch_shape[1], (cam_param['princpt'][1]-face_bbox[1])/face_bbox[3]*cfg.face_patch_shape[0]], dtype=np.float32)}

        data = {'img': img, 'mask': mask, 'albedo': albedo, 'face_patch': face_patch, 'face_bbox': face_bbox, 'depth': depth, 'normal': normal, 'seg': seg, 'cam_param': cam_param, 'cam_param_face': cam_param_face, 'split': split, 'frame_idx': frame_idx} # face_bbox: crops the GT mask for the face patch

        if self.is_train:  # self.*: the worker's cfg has no set_args (Windows)
            data['kind'] = kind
            # part crops of the body anchors (preprocess crop_seg_parts.py; the SR ones under captured_sr). every item carries every
            # key so the collate stays uniform: a frame without the patch gets a dummy and body_patch_valid 0. each patch keeps its
            # own size; its camera is the split camera seen through the box, like cam_param_face
            body_patch, body_bbox, body_patch_valid, cam_param_body = {}, {}, {}, {}
            for key, part in self.body_patch_dirs.items():
                patch_dir = osp.join(self.parts_patch_dir.get(read_split, ''), part)
                patch_path = osp.join(self.root_path, read_split, patch_dir, 'images', str(frame_idx) + '.png')
                if kind == 'body_anchor' and read_split in self.parts_patch_dir and osp.isfile(patch_path):
                    with open(osp.join(self.root_path, read_split, patch_dir, 'bbox', str(frame_idx) + '.json')) as f:
                        bbox = np.array(json.load(f), dtype=np.float32)  # xywh in the split image
                    # a box scaled for a different image (an older, larger captured_sr) leaves the frame: the model would
                    # crop an empty mask target out of it. drop the patch instead, and say so once
                    if min(bbox[0], bbox[1]) < -1 or bbox[0]+bbox[2] > img.shape[2]+1 or bbox[1]+bbox[3] > img.shape[1]+1:
                        if key not in self.bad_bbox_warned:
                            self.bad_bbox_warned.add(key)
                            print('%s %s: bbox %s leaves the %dx%d image. patch dropped (rerun run_captured.py to rewrite the boxes)'
                                  % (read_split, key, bbox.astype(int).tolist(), img.shape[1], img.shape[2]))
                    else:
                        body_patch[key] = self.transform(load_img(patch_path).astype(np.float32))/255.
                        body_bbox[key] = bbox
                        body_patch_valid[key] = np.array(1, dtype=np.float32)
                if key not in body_patch:
                    body_patch[key] = torch.ones((3, 8, 8)).float()
                    body_bbox[key] = np.array([0, 0, 1, 1], dtype=np.float32)
                    body_patch_valid[key] = np.array(0, dtype=np.float32)
                h, w = body_patch[key].shape[1:]
                cam_param_body[key] = {'R': cam_param['R'], 't': cam_param['t'],
                                       'focal': np.array([cam_param['focal'][0]/body_bbox[key][2]*w, cam_param['focal'][1]/body_bbox[key][3]*h], dtype=np.float32),
                                       'princpt': np.array([(cam_param['princpt'][0]-body_bbox[key][0])/body_bbox[key][2]*w, (cam_param['princpt'][1]-body_bbox[key][1])/body_bbox[key][3]*h], dtype=np.float32)}
            data.update({'body_patch': body_patch, 'body_bbox': body_bbox, 'body_patch_valid': body_patch_valid, 'cam_param_body': cam_param_body})

        return data
