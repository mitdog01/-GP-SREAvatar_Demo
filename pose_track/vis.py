import torch
import os
import os.path as osp
from pytorch3d.io import save_ply
from glob import glob
from tqdm import tqdm
import sys
sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..', 'preprocess', 'main'))
sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..', 'preprocess', 'common'))
from utils.smflix import smflix # SMFLIX layer (shape 100 + betas_head 300), what run_smflix.py outputs
import cv2
import json
import numpy as np
import argparse
os.environ["PYOPENGL_PLATFORM"] = "egl"
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
PointLights,
PerspectiveCameras,
Materials,
SoftPhongShader,
RasterizationSettings,
MeshRenderer,
MeshRendererWithFragments,
MeshRasterizer,
TexturesVertex,
TexturesUV)

def render_mesh(vert, face, cam_param, bkg, blend_ratio=1.0, textures=None): # textures
    vert = vert[None]
    face = face[None]
    cam_param = {k: v[None] for k,v in cam_param.items()}
    render_shape = (bkg.shape[0], bkg.shape[1]) # height, width

    batch_size, vertex_num = vert.shape[:2]
    if textures is None:
        textures = TexturesVertex(verts_features=torch.ones((batch_size,vertex_num,3)).float().cuda())
    vert = torch.stack((-vert[:,:,0], -vert[:,:,1], vert[:,:,2]),2) # reverse x- and y-axis following PyTorch3D axis direction
    mesh = Meshes(vert, face, textures)

    cameras = PerspectiveCameras(focal_length=cam_param['focal'], 
                                principal_point=cam_param['princpt'], 
                                device='cuda',
                                in_ndc=False,
                                image_size=torch.LongTensor(render_shape).cuda().view(1,2))
    raster_settings = RasterizationSettings(image_size=render_shape, blur_radius=0.0, faces_per_pixel=1, bin_size=0, perspective_correct=True)
    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings).cuda()
    lights = PointLights(device='cuda')
    shader = SoftPhongShader(device='cuda', cameras=cameras, lights=lights)
    materials = Materials(
	device='cuda',
	specular_color=[[0.0, 0.0, 0.0]],
	shininess=0.0
    )

    # render
    with torch.no_grad():
        renderer = MeshRendererWithFragments(rasterizer=rasterizer, shader=shader)
        images, fragments = renderer(mesh, materials=materials)
 
    # background masking
    is_bkg = (fragments.zbuf <= 0).float().cpu().numpy()[0]
    render = images[0,:,:,:3].cpu().numpy()
    fg = render * blend_ratio + bkg/255 * (1 - blend_ratio)
    render = fg * (1 - is_bkg) * 255 + bkg * is_bkg
    return render   

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, dest='root_path')
    parser.add_argument('--data_format', type=str, dest='data_format')
    args = parser.parse_args()
    assert args.root_path, "Please set root_path."
    assert args.data_format in ['image', 'video'], "Please set data_format."
    return args

args = parse_args()
root_path = args.root_path
data_format = args.data_format
smplx_layer = smflix.layer.cuda()
asset_path = osp.join(osp.dirname(osp.abspath(__file__)), '..', 'assets', 'texture')
tex_map = cv2.imread(osp.join(asset_path, 'smflix_wo_teeth.png')) # keep BGR: render_mesh blends with a BGR bkg and cv2 writes BGR
if tex_map is None: # the texture only colours the overlay; without it the mesh renders flat grey
    print('warning: %s is missing, rendering the mesh without a texture' % osp.join(asset_path, 'smflix_wo_teeth.png'))
    tex_map = np.full((1024, 1024, 3), 200, dtype=np.uint8)
uv = np.load(osp.join(asset_path, 'smplx_uv', 'smflix_wo_teeth.npz'))['uv_coordinates'].astype(np.float32)
assert len(uv) == len(smplx_layer.faces)*3, 'uv/face mismatch: %d uvs for %d faces' % (len(uv), len(smplx_layer.faces))
textures = TexturesUV(maps=torch.FloatTensor(tex_map).cuda()[None]/255., faces_uvs=torch.arange(len(uv)).cuda().reshape(1,-1,3), verts_uvs=torch.FloatTensor(uv).cuda()[None])

param_path = osp.join(root_path, 'smplx', 'params') if osp.isdir(osp.join(root_path, 'smplx', 'params')) else osp.join(root_path, 'smplx_init') # or run_smflix.py layout
smplx_param_path_list = glob(osp.join(param_path, '*.json'))
with open(osp.join(root_path, 'smflix_init', 'betas_head.json')) as f:
    betas_head = torch.FloatTensor(json.load(f)).cuda().view(1,-1)
frame_idx_list = sorted([int(osp.basename(x)[:-5]) for x in smplx_param_path_list])
if data_format == 'video':
    img_height, img_width = cv2.imread(osp.join(root_path, 'images', str(frame_idx_list[0]) + '.png')).shape[:2]
    video_save = cv2.VideoWriter(osp.join(root_path, 'smplx.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (img_width*3, img_height)) # image | white mesh | textured mesh

for frame_idx in tqdm(frame_idx_list):
    # load smplx parameter
    with open(osp.join(param_path, str(frame_idx) + '.json')) as f:
        smplx_param = {k: torch.FloatTensor(v).view(1,-1).cuda() for k,v in json.load(f).items()}

    # get mesh
    with torch.no_grad():
        output = smplx_layer(global_orient=smplx_param['root_pose'], body_pose=smplx_param['body_pose'], jaw_pose=smplx_param['jaw_pose'], leye_pose=smplx_param['leye_pose'], reye_pose=smplx_param['reye_pose'], left_hand_pose=smplx_param['lhand_pose'], right_hand_pose=smplx_param['rhand_pose'], expression=smplx_param['expr'], eyelid=smplx_param['eyelid'], betas=smplx_param['shape'][:,:smflix.shape_param_dim], betas_head=betas_head)
    vert = output.vertices[0].detach() + smplx_param['trans'] # run_smflix.py saves trans as a camera-space offset, not SMPL-X transl

    # render mesh
    with open(osp.join(root_path, 'cam_params', str(frame_idx) + '.json')) as f:
        cam_param = {k: torch.FloatTensor(v).cuda() for k,v in json.load(f).items()}
    img = cv2.imread(osp.join(root_path, 'images', str(frame_idx) + '.png'))
    render = render_mesh(vert, torch.LongTensor(smplx_layer.faces).cuda(), cam_param, img, blend_ratio=0.7)
    if data_format == 'video':
        render_tex = render_mesh(vert, torch.LongTensor(smplx_layer.faces).cuda(), cam_param, img, blend_ratio=1.0, textures=textures)
        frame = np.concatenate((img, render, render_tex),1)
        frame = cv2.putText(frame, str(frame_idx), (int(img_width*0.1), int(img_height*0.1)), cv2.FONT_HERSHEY_PLAIN, 2.0, (0,0,255), 3)
        video_save.write(frame.astype(np.uint8))
    elif args.data_format == 'image':
        save_path = osp.join(root_path, 'smplx', 'renders')
        os.makedirs(save_path, exist_ok=True)
        cv2.imwrite(osp.join(save_path, str(frame_idx) + '.png'), render)

    # save mesh
    # disabled: nothing reads smplx/meshes (viewer and animate.py use the params), and it is hundreds of MB per motion
    # save_path = osp.join(root_path, 'smplx', 'meshes')
    # os.makedirs(save_path, exist_ok=True)
    # save_ply(osp.join(save_path, str(frame_idx) + '.ply'), vert.cpu(), torch.LongTensor(smplx_layer.faces))


