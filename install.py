"""SRE-Avatar installer (Windows and Linux).

Run it through install.bat / install.sh, which create and activate the conda env first, or by hand inside that env:

    python install.py                      # full pipeline: every step below
    python install.py --viewer_only        # only what avatar/main/viewer.py needs
    python install.py --steps weights      # chosen steps (python install.py --list shows them)
    python install.py --steps check        # report what is installed and what is missing

Steps (every step can be rerun: what is already there is kept)
    env           python packages
    cuda_ext      pytorch3d, diff-gaussian-rasterization and mmcv (CUDA ops), built for this PC's GPU
    modules       third-party repos cloned at pinned commits into third_modules/, then third_modules_patch/ copied on top
    weights       checkpoints of the third-party modules (about 65 GB)
    comfyui       ComfyUI with its own python and the SCAIL-2 models (about 28 GB)
    human_models  SMFLIX model, and a check of the SMPL-X / FLAME / MANO files (their licenses do not let us ship them)
    motions       driving motions of the synthetic-data generation
    avatars       trained example avatars for the viewer (--viewer_only, or --steps avatars)
    links         links from the code folders into third_modules/
    check         report
    comfyui_test  launch ComfyUI once and check the SCAIL-2 nodes and models (not run by default)

Windows needs Visual Studio Build Tools (C++) and CUDA Toolkit 12.8; both OSes need git and conda.
"""
import argparse
import os
import shutil
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TM = ROOT / 'third_modules'
PATCH = ROOT / 'third_modules_patch'
HM = TM / 'human_model_files'
MOTION_DIR = ROOT / 'preprocess' / 'tools' / 'prepare_training_video_generation'
COMFY_ROOT = Path(os.environ.get('SCAIL2_COMFY_ROOT') or TM / 'ComfyUI')
WIN = os.name == 'nt'
PY = sys.executable
HF = 'https://huggingface.co/'

# ------------------------------------------------------------------------------------------------ what gets installed
# name: (url, commit, parent folder under third_modules/). the commits are the ones the paper's results were made with
MODULES = {
    'sapiens': ('https://github.com/facebookresearch/sapiens.git', 'd1fe008e6c04c711a6e517dde80d05f3d8cfb13d'),
    'segment-anything': ('https://github.com/facebookresearch/segment-anything.git', '6fdee8f2727f4506cfbbe553e23b895e27956588'),
    'Intrinsic': ('https://github.com/compphoto/Intrinsic.git', 'd9741e99b2997e679c4055e7e1f773498b791288'),
    'SUPIR': ('https://github.com/Fanghua-Yu/SUPIR.git', 'bda91af2000042f8bedfec8897d92917e67c1d88'),
    'LivePortrait': ('https://github.com/KlingTeam/LivePortrait.git', '9b294b3d0536135442ea73cb01e6cb3ca7029dd3'),
    'RobustVideoMatting': ('https://github.com/PeterL1n/RobustVideoMatting.git', '53d74c6826735f01f4406b5ca9075eee27bec094'),
    'SMFLIX': ('https://github.com/XRLab-KU/SMFLIX.git', 'd1e1276b56a54142cc1cd206af188f6c1aec20fc'),
    'RealDenseFace': ('https://github.com/LinzhouLi/RealDenseFace.git', '2821455af2c5d8996aec14000b37abf5dacc24f1'),
    'HyPlaneHead': ('https://github.com/aigc3d/HyPlaneHead.git', 'd10dc0ab01eb0167801ae01ca49ee67349b0fe2e'),
    'HyPlaneHead/tddfa': ('https://github.com/cleardusk/3DDFA_V2.git', '1b6c67601abffc1e9f248b291708aef0e43b55ae'),
}
MIP_SPLATTING = ('https://github.com/autonomousvision/mip-splatting.git', 'dda02ab5ecf45d6edb8c540d9bb65c7e451345a9')
PYTORCH3D = ('https://github.com/facebookresearch/pytorch3d.git', '75ebeeaea0908c5527e7b1e305fbc7681382db47') # tag V0.7.8 (capital V)
MMCV = ('https://github.com/open-mmlab/mmcv.git', 'v2.1.0')
COMFYUI = ('https://github.com/comfyanonymous/ComfyUI.git', '2255709aa0be2deade91c7c80cda49d31b73906f') # 2026-09-23: WanSCAILToVideo, SCAIL2ColoredMask and SAM3_* are built in
TORCH_INDEX = 'https://download.pytorch.org/whl/cu128'
FFMPEG_CONDA = 'ffmpeg=6.1.1' # Windows: into the env, when there is no ffmpeg on PATH (Linux: environment.yml). the version of the Linux env

# (path under third_modules/, url, size in bytes or None)
SAPIENS_CKPT = 'sapiens/lite/scripts/demo/torchscript/checkpoints/'
SUPIR_W = 'SUPIR/pretrained_weights/'
LP_W = 'LivePortrait/pretrained_weights/'
WEIGHTS = [
    (SAPIENS_CKPT + 'rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth', HF + 'facebook/sapiens-pose-bbox-detector/resolve/c844c2df76f1613d7c5e2910d8bf30039a55a386/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth', 99149914),
    (SAPIENS_CKPT + 'sapiens_1b_coco_wholebody_best_coco_wholebody_AP_727_torchscript.pt2', HF + 'noahcao/sapiens-pose-coco/resolve/main/sapiens_lite_host/torchscript/pose/checkpoints/sapiens_1b/sapiens_1b_coco_wholebody_best_coco_wholebody_AP_727_torchscript.pt2', 4676515149),
    (SAPIENS_CKPT + 'sapiens_1b_render_people_epoch_88_torchscript.pt2', HF + 'facebook/sapiens-depth-1b-torchscript/resolve/main/sapiens_1b_render_people_epoch_88_torchscript.pt2', 4625326609),
    (SAPIENS_CKPT + 'sapiens_1b_normal_render_people_epoch_115_torchscript.pt2', HF + 'facebook/sapiens-normal-1b-torchscript/resolve/main/sapiens_1b_normal_render_people_epoch_115_torchscript.pt2', 4716203073),
    (SAPIENS_CKPT + 'sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_torchscript.pt2', HF + 'facebook/sapiens-seg-1b-torchscript/resolve/main/sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_torchscript.pt2', 4716314057),
    ('segment-anything/sam_vit_h_4b8939.pth', 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth', 2564550879),
    ('Intrinsic/final_weights.pt', 'https://github.com/compphoto/Intrinsic/releases/download/v1.0/final_weights.pt', 508255249),
    ('RobustVideoMatting/model/rvm_resnet50.pth', 'https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50.pth', 107905875),
    ('SMFLIX/pretrained_models/yolov8x.pt', 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x.pt', 136890692),
    ('HyPlaneHead/weights/hyplanehead-ckpt.pkl', 'https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/data/for_lingteng/checkpoints/nips2025/hyplanehead/hyplanehead-ckpt.pkl', 563077850),
    ('HyPlaneHead/weights/vgg16.pt', 'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/vgg16.pt', 553469545),
    # SUPIR: what test.py --no_llava reads (CKPT_PTH.py, options/SUPIR_v0.yaml). SUPIR-v0F itself comes from Google Drive below
    (SUPIR_W + 'sd_xl_base_1.0_0.9vae.safetensors', HF + 'stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0_0.9vae.safetensors', 6938078334),
    (SUPIR_W + 'CLIP-ViT-bigG-14-laion2B-39B-b160k/open_clip_pytorch_model.bin', HF + 'laion/CLIP-ViT-bigG-14-laion2B-39B-b160k/resolve/main/open_clip_pytorch_model.bin', 10158638769),
] + [
    (SUPIR_W + 'clip-vit-large-patch14/' + name, HF + 'openai/clip-vit-large-patch14/resolve/main/' + name, size)
    for name, size in [('config.json', None), ('merges.txt', None), ('preprocessor_config.json', None), ('special_tokens_map.json', None),
                       ('tokenizer.json', None), ('tokenizer_config.json', None), ('vocab.json', None), ('pytorch_model.bin', 1710671599)]
] + [
    (LP_W + name, HF + 'KlingTeam/LivePortrait/resolve/main/' + name, size)
    for name, size in [('insightface/models/buffalo_l/2d106det.onnx', 5030888), ('insightface/models/buffalo_l/det_10g.onnx', 16923827),
                       ('liveportrait/base_models/appearance_feature_extractor.pth', 3387959), ('liveportrait/base_models/motion_extractor.pth', 112545506),
                       ('liveportrait/base_models/spade_generator.pth', 221813590), ('liveportrait/base_models/warping_module.pth', 182180086),
                       ('liveportrait/landmark.onnx', 114666491), ('liveportrait/retargeting_models/stitching_retargeting_module.pth', 2393098)]
]
# Google Drive: (file id, zip?, {name inside the zip or '': path under third_modules/})
DRIVE_WEIGHTS = [
    ('1aTLhTLUKK8nkNAotB7kZgfKc8SGA_TL2', False, {'': SUPIR_W + 'SUPIR-v0F.ckpt'}), # https://github.com/Fanghua-Yu/SUPIR
    ('1hIXuJKandA10GOQSXNTanGKXTCpcTxXA', True, {'smflixnet.pt': 'SMFLIX/pretrained_models/smflixnet.pt'}), # https://github.com/XRLab-KU/SMFLIX
    ('1eLlN_BCFMn0jSo0lNwBFqtI6igTh7Nc3', True, {'vits.pth': 'RealDenseFace/weights/realdenseface/vits.pth', # https://github.com/LinzhouLi/RealDenseFace
                                                  'vitb.pth': 'RealDenseFace/weights/realdenseface/vitb.pth',
                                                  'face_box.pth': 'RealDenseFace/weights/facebox/face_box.pth',
                                                  'flame_assets.npz': 'RealDenseFace/weights/flame/flame_assets.npz'}),
]
# ComfyUI/models/<path>: (url folder, size)
COMFY_MODELS = {
    'diffusion_models/wan2.1_14B_SCAIL_2_fp8_scaled.safetensors': ('Comfy-Org/SCAIL-2/resolve/main/diffusion_models', 17694586857),
    'loras/wan2.1_SCAIL_2_DPO_lora_bf16.safetensors': ('Comfy-Org/SCAIL-2/resolve/main/loras', 1226936552),
    'loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors': ('Kijai/WanVideo_comfy/resolve/main/Lightx2v', 738005744),
    'checkpoints/sam3.1_multiplex_fp16.safetensors': ('Comfy-Org/sam3.1/resolve/main/checkpoints', 1745546848),
    'vae/Wan2_1_VAE_bf16.safetensors': ('Kijai/WanVideo_comfy/resolve/main', 253806278),
    'clip_vision/clip_vision_h.safetensors': ('Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision', 1264219396),
    'text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors': ('Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders', 6735906897),
}

# human models. SMFLIX is ours; the rest is under the licenses of SMPL-X, FLAME and MANO and has to be downloaded by the user
SMFLIX_ZIP_ID = '1vaLSxP-FaMEUZdPkt1ZHOcNX1m_msM5Y'
HUMAN_MODELS_ZIP_ID = '12M3lazwgS_ycK5yd4Bv2CziAY_sh9WYP' # our human_model_files.zip: the HUMAN_MODELS files below and RDF_FLAME, as paths under third_modules/
SMPLX_URL, FLAME_URL, MANO_URL = 'https://smpl-x.is.tue.mpg.de', 'https://flame.is.tue.mpg.de', 'https://mano.is.tue.mpg.de'
HUMAN_MODELS = [ # (path under third_modules/human_model_files/, where it comes from, needed by the viewer)
    ('smflix/SMFLIX_NEUTRAL.npz', 'SMFLIX (downloaded by this script)', True),
    ('smplx/SMPL-X__FLAME_vertex_ids.npy', SMPLX_URL, True),
    ('smplx/MANO_SMPLX_vertex_ids.pkl', SMPLX_URL, True),
    ('smplx/smplx_flip_correspondences.npz', SMPLX_URL, False),
    ('mano/MANO_RIGHT.pkl', MANO_URL, True),
    ('mano/MANO_LEFT.pkl', MANO_URL, True),
    ('flame/FLAME_NEUTRAL.pkl', FLAME_URL + ' (FLAME 2020: the neutral model, saved as FLAME_NEUTRAL.pkl)', True),
    ('flame/flame_static_embedding.pkl', FLAME_URL, True),
    ('flame/flame_dynamic_embedding.npy', FLAME_URL, True),
    ('flame/2019/generic_model.pkl', FLAME_URL + ' (FLAME 2019)', True),
    ('flame/FLAME_masks.pkl', FLAME_URL + ' (FLAME vertex masks)', False),
]
RDF_FLAME = ('RealDenseFace/weights/flame/flame2023.pkl', FLAME_URL + ' (FLAME 2023)')

# release assets of this repository
AVATARS_ZIP_ID = '1VwkLUbPD6J_gllrm0Q47uESqLMozQgfK'
MOTIONS_ZIP_ID = '1dmW11ODxgH-Y_GUNwSNKqwI0ztPNshIC' # motions.zip: motion_3, motion_7, head_motion, face_motion_0
MOTIONS = ['motion_3', 'motion_7', 'head_motion', 'face_motion_0']

# link -> target under third_modules/. the drivers of preprocess/tools enter the modules through these
LINKS = {
    'avatar/common/utils/human_model_files': 'human_model_files',
    'preprocess/common/utils/human_model_files': 'human_model_files',
    'preprocess/tools/sapiens': 'sapiens',
    'preprocess/tools/segment-anything': 'segment-anything',
    'preprocess/tools/Intrinsic': 'Intrinsic',
    'preprocess/tools/SUPIR': 'SUPIR',
    'preprocess/tools/LivePortrait': 'LivePortrait',
    'preprocess/tools/RobustVideoMatting': 'RobustVideoMatting',
    'preprocess/tools/SMFLIX': 'SMFLIX',
}
VIEWER_LINKS = ['avatar/common/utils/human_model_files']


# -------------------------------------------------------------------------------------------------------------- helpers
def log(msg):
    print('\n[install] ' + msg, flush=True)


def run(cmd, cwd=None, env=None, check=True):
    cmd = [str(c) for c in cmd]
    print('  $ ' + ' '.join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=check).returncode


def pip(*args, cwd=None, env=None, python=PY):
    run([python, '-m', 'pip', 'install'] + list(args), cwd=cwd, env=env)


def importable(module, python=PY):
    return subprocess.run([str(python), '-c', 'import ' + module], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def hf_token():
    """Hugging Face token for gated repos: $HF_TOKEN, or the one 'huggingface-cli login' saved."""
    token = os.environ.get('HF_TOKEN')
    if not token:
        path = Path(os.environ.get('HF_HOME') or Path.home() / '.cache' / 'huggingface') / 'token'
        token = path.read_text().strip() if path.is_file() else None
    return token or None


def download(url, dst, size=None):
    """Download url to dst, resuming a partial file. size: expected bytes, used to tell a complete file from a broken one."""
    dst = Path(dst)
    if dst.is_file() and (size is None or dst.stat().st_size == size) and dst.stat().st_size > 0:
        print('  have ' + str(dst.relative_to(ROOT) if ROOT in dst.parents else dst))
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + '.part')
    print('  get  %s\n       <- %s' % (dst, url))
    for attempt in range(5):
        start = part.stat().st_size if part.is_file() else 0
        req = urllib.request.Request(url, headers={'User-Agent': 'sreavatar-install'})
        if url.startswith(HF) and hf_token(): # unredirected: the file itself comes from a signed CDN url
            req.add_unredirected_header('Authorization', 'Bearer ' + hf_token())
        if start:
            req.add_header('Range', 'bytes=%d-' % start)
        try:
            with urllib.request.urlopen(req, timeout=60) as res:
                resumed = res.status == 206
                total = int(res.headers.get('Content-Length') or 0) + (start if resumed else 0)
                done, last = (start if resumed else 0), 0
                with open(part, 'ab' if resumed else 'wb') as f:
                    while True:
                        chunk = res.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 1:
                            last = time.time()
                            print('\r       %.1f / %.1f MB' % (done / 2**20, total / 2**20), end='', flush=True)
            print()
            if total and part.stat().st_size != total:
                raise IOError('incomplete download (%d of %d bytes)' % (part.stat().st_size, total))
            break
        except urllib.error.HTTPError as e:
            if e.code == 416 and start: # the partial file is already the whole file, or it is stale
                if size is not None and start == size:
                    break
                part.unlink()
                continue
            if e.code in (401, 403) and url.startswith(HF): # a gated repo
                repo = '/'.join(url[len(HF):].split('/')[:2])
                sys.exit('  ERROR: HTTP %d for %s\n'
                         '  %s is gated on Hugging Face. Log in at https://huggingface.co, accept its terms at\n'
                         '      %s%s\n'
                         '  then give the installer a token (https://huggingface.co/settings/tokens, read access):\n'
                         '      huggingface-cli login      or      %s HF_TOKEN=hf_...\n'
                         '  and run the weights step again.' % (e.code, dst.name, repo, HF, repo, 'set' if WIN else 'export'))
            if attempt == 4 or (400 <= e.code < 500 and e.code != 429): # e.g. 404: retrying does not help
                raise
            print('\n       HTTP %d, retrying' % e.code)
            time.sleep(5)
        except (urllib.error.URLError, IOError, OSError) as e:
            if attempt == 4:
                raise
            print('\n       %s, retrying' % e)
            time.sleep(5)
    if size is not None and part.stat().st_size != size:
        print('  WARNING: %s is %d bytes, %d were expected. The file may have been updated upstream.' % (dst.name, part.stat().st_size, size))
    part.replace(dst)


def gdown(file_id, dst):
    """Google Drive download. Returns False (after saying where to get the file) when Drive refuses, which it does for popular files."""
    dst = Path(dst)
    if dst.is_file() and dst.stat().st_size > 0:
        return True
    if not importable('gdown'):
        pip('gdown')
    dst.parent.mkdir(parents=True, exist_ok=True)
    run([PY, '-m', 'gdown', file_id, '-O', dst], check=False)
    if dst.is_file() and dst.stat().st_size > 0:
        return True
    print('  WARNING: Google Drive did not serve the file. Download it in a browser from\n'
          '      https://drive.google.com/file/d/%s/view\n    save it as %s and run this step again.' % (file_id, dst))
    return False


def unzip_members(zip_path, wanted):
    """wanted: {file name inside the zip, or a path ending: destination}. Returns the names that were not found."""
    missing = []
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith('/')]
        for key, dst in wanted.items():
            match = [n for n in names if n == key or n.endswith('/' + key)]
            if not match:
                missing.append(key)
                continue
            dst = Path(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if z.getinfo(match[0]).flag_bits & 0x1:
                if not unzip_encrypted(zip_path, match[0], dst):
                    missing.append(key)
                    continue
            else:
                with z.open(match[0]) as src, open(dst, 'wb') as out:
                    shutil.copyfileobj(src, out)
            print('  unzipped ' + str(dst))
    return missing


ZIP_PASSWORDS = { # zip file name inside: (environment variable with its password, where the password is given)
    'smflixnet.pt': ('SMFLIX_PASSWORD', 'the SMFLIX project page https://xrlabku.webflow.io/papers/smflix'), # not public: requested there
}


def unzip_encrypted(zip_path, member, dst):
    """Extract a password-protected member (ZipCrypto) with unzip or bsdtar; Python's own decryption runs at about 1 MB/s."""
    var, source = ZIP_PASSWORDS.get(Path(member).name, ('ZIP_PASSWORD', 'its authors'))
    pwd = os.environ.get(var)
    if not pwd:
        print('  WARNING: %s in %s is password-protected. Get the password by following the instructions on %s.\n'
              '  Set it and run this step again:  %s %s=...\n'
              '  or unzip the file yourself to %s' % (member, zip_path.name, source, 'set' if WIN else 'export', var, dst))
        return False
    tmp = dst.parent / ('_unzip_' + dst.name)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tools = []
    if shutil.which('unzip'):
        tools.append([shutil.which('unzip'), '-o', '-q', '-P', pwd, str(zip_path), member, '-d', str(tmp)])
    for tar in ([str(Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'tar.exe')] if WIN else []) + [shutil.which('bsdtar')]:
        if tar and Path(tar).is_file(): # libarchive's tar reads zip files and their passwords; GNU tar does not
            tools.append([tar, '-x', '-f', str(zip_path), '--passphrase', pwd, '-C', str(tmp), member])
    try:
        for cmd in tools:
            print('  extracting %s with %s' % (member, Path(cmd[0]).name))
            if subprocess.run(cmd).returncode == 0 and (tmp / member).is_file():
                (tmp / member).replace(dst)
                return True
        if tools:
            print('  WARNING: could not extract %s. Check %s (a wrong password?).' % (member, var))
            return False
        print('  extracting %s with Python (no unzip or bsdtar here): about an hour for a few GB' % member)
        try:
            with zipfile.ZipFile(zip_path) as z, z.open(member, pwd=pwd.encode()) as src, open(dst, 'wb') as out:
                shutil.copyfileobj(src, out)
            return True
        except RuntimeError as e: # a wrong password
            dst.unlink(missing_ok=True)
            print('  WARNING: %s: %s. Check %s.' % (member, e, var))
            return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def clone(url, dst, commit, recursive=False):
    dst = Path(dst)
    if (dst / '.git').exists():
        print('  have ' + str(dst))
    elif dst.exists() and any(dst.iterdir()):
        print('  WARNING: %s exists and is not a git clone: left as it is (expected %s at %s)' % (dst, url, commit))
        return
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        run(['git', 'clone'] + (['--recursive'] if recursive else []) + [url, dst])
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=str(dst), capture_output=True, text=True).stdout.strip()
    want = subprocess.run(['git', 'rev-parse', '-q', '--verify', commit + '^{commit}'], cwd=str(dst), capture_output=True, text=True).stdout.strip()
    if not want:
        run(['git', 'fetch', '-q', '--tags', 'origin'], cwd=dst)
    if head != want or not want:
        run(['git', '-c', 'advice.detachedHead=false', 'checkout', '-q', commit], cwd=dst)
        if recursive:
            run(['git', 'submodule', 'update', '--init', '--recursive'], cwd=dst)


def make_link(link, target):
    """Directory link: a junction on Windows (no admin rights needed), a symlink on Linux."""
    link, target = Path(link), Path(target)
    if not target.is_dir():
        print('  WARNING: %s does not exist yet, link not made: %s' % (target, link))
        return
    if link.is_symlink() or link.exists():
        try:
            if link.resolve() == target.resolve():
                print('  have ' + str(link))
                return
        except OSError:
            pass
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif not any(link.iterdir()):
            link.rmdir()
        else:
            try:
                os.rmdir(link) # a junction to another place: removes the link only
            except OSError:
                print('  WARNING: %s is a real folder with files in it: left as it is' % link)
                return
    link.parent.mkdir(parents=True, exist_ok=True)
    if WIN:
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(target.resolve())], check=True, stdout=subprocess.DEVNULL)
    else:
        os.symlink(os.path.relpath(target, link.parent), link, target_is_directory=True)
    print('  link %s -> %s' % (link, target))


_BUILD_ENV = None
def build_env():
    """Environment for compiling CUDA extensions. Windows: MSVC (vcvars64) and the CUDA 12.8 toolkit torch was built with."""
    global _BUILD_ENV
    if _BUILD_ENV is not None:
        return _BUILD_ENV
    env = os.environ.copy()
    env['FORCE_CUDA'] = '1'
    if WIN:
        if not (shutil.which('cl') and env.get('INCLUDE')):
            vswhere = Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / 'Microsoft Visual Studio' / 'Installer' / 'vswhere.exe'
            if not vswhere.is_file():
                sys.exit('  ERROR: vswhere.exe not found. Install Visual Studio Build Tools with "Desktop development with C++".')
            vs = subprocess.run([str(vswhere), '-products', '*', '-latest', '-property', 'installationPath'], capture_output=True, text=True).stdout.strip().splitlines()
            vcvars = Path(vs[0]) / 'VC' / 'Auxiliary' / 'Build' / 'vcvars64.bat' if vs else None
            if vcvars is None or not vcvars.is_file():
                sys.exit('  ERROR: vcvars64.bat not found. Install the C++ workload of Visual Studio Build Tools.')
            ver = os.environ.get('SREAVATAR_VCVARS_VER') # e.g. 14.29, when CUDA rejects the newest toolset
            print('  loading MSVC: %s' % vcvars)
            out = subprocess.run('cmd /s /c ""%s" %s >nul 2>&1 && set"' % (vcvars, '-vcvars_ver=' + ver if ver else ''), capture_output=True, text=True)
            if out.returncode != 0:
                sys.exit('  ERROR: vcvars64.bat failed')
            for line in out.stdout.splitlines():
                key, sep, value = line.partition('=')
                if sep and key:
                    env[key] = value
        cuda = Path(os.environ.get('CUDA_HOME') or r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8')
        if not (cuda / 'bin' / 'nvcc.exe').is_file():
            sys.exit('  ERROR: nvcc.exe not found under %s. Install CUDA Toolkit 12.8, or set CUDA_HOME.' % cuda)
        env['CUDA_HOME'] = env['CUDA_PATH'] = str(cuda)
        env['PATH'] = str(cuda / 'bin') + os.pathsep + env.get('PATH', '')
        env['DISTUTILS_USE_SDK'] = '1'
    _BUILD_ENV = env
    return env


# ---------------------------------------------------------------------------------------------------------------- steps
def step_env(args):
    if args.viewer_only:
        pip('-r', ROOT / 'requirements_viewer.txt')
        chumpy = [l for l in (ROOT / 'requirements.txt').read_text(encoding='utf-8').splitlines() if 'chumpy' in l]
        pip('--no-build-isolation', *chumpy) # after numpy: its setup.py imports it
        return
    if WIN:
        # environment_win.yml lists the packages as a conda env file. its three ./wheels_win wheels are what cuda_ext builds
        lines, in_pip = [], False
        for line in (ROOT / 'environment_win.yml').read_text(encoding='utf-8').splitlines():
            if line.strip() == '- pip:':
                in_pip = True
            elif in_pip and line.startswith('    - '):
                item = line[6:].split(' #')[0].strip()
                if item and not item.startswith('./wheels_win/'):
                    lines.append(item)
        req = TM / 'requirements_win.txt'
        TM.mkdir(exist_ok=True)
        req.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        pip('-r', req)
    elif not importable('torch'):
        sys.exit('  ERROR: torch is not installed in this env. On Linux create the env first (install.sh does it):\n'
                 '      conda env create -n sreavatar -f environment.yml')
    # chrislib, chumpy, altered_midas. the constraints keep pip from upgrading the pinned packages
    pip('--no-build-isolation', '-c', ROOT / 'constraints.txt', '-r', ROOT / 'requirements.txt')
    import importlib.util
    importlib.invalidate_caches()
    spec =importlib.util.find_spec('torchgeometry')
    if spec is None:
        sys.exit('  ERROR: torchgeometry is not installed')
    dst = Path(spec.origin).parent / 'core' / 'conversions.py'
    shutil.copyfile(TM / 'torchgeometry_bug_fixed' / 'core' / 'conversions.py', dst) # torchgeometry 0.1.2 fails on torch >= 1.2 (1 - bool mask)
    print('  patched ' + str(dst))
    ensure_ffmpeg()


def ffmpeg_works():
    """LivePortrait runs the ffmpeg and ffprobe programs. Both have to be on PATH and start."""
    for name in ('ffmpeg', 'ffprobe'):
        exe = shutil.which(name)
        if not exe or subprocess.run([exe, '-version'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
            return False
    return True


def ensure_ffmpeg():
    if ffmpeg_works():
        print('  have ffmpeg, ffprobe')
        return
    if not WIN: # environment.yml brings them; they fail to start when the env's libarchive is not the one tesseract was built for
        print('  WARNING: ffmpeg/ffprobe of this env do not start. Install the libarchive environment.yml names:\n'
              '      conda install --override-channels -c defaults -c conda-forge "libarchive=3.6.2=hfab0078_4"')
        return
    conda = os.environ.get('CONDA_EXE')
    if not conda: # not run inside a conda env
        print('  WARNING: ffmpeg and ffprobe are not on PATH. Install FFmpeg (https://ffmpeg.org/download.html) and add its bin folder to PATH.')
        return
    run([conda, 'install', '-y', '-p', os.environ.get('CONDA_PREFIX') or sys.prefix, '--override-channels', '-c', 'conda-forge', FFMPEG_CONDA])


def step_cuda_ext(args):
    mip = TM / 'mip-splatting'
    clone(MIP_SPLATTING[0], mip, MIP_SPLATTING[1], recursive=True)
    if WIN:
        steps = ['pytorch3d', 'dgr'] + ([] if args.viewer_only else ['mmcv'])
        run([PY, ROOT / 'build_cuda_ext_win.py', '--steps'] + steps + (['--force'] if args.force else []), env=build_env())
        return
    if args.force or not importable('pytorch3d'):
        clone(PYTORCH3D[0], TM / 'pytorch3d', PYTORCH3D[1])
        pip('--no-build-isolation', '.', cwd=TM / 'pytorch3d', env=build_env())
    else:
        print('  have pytorch3d')
    if args.force or not importable('diff_gaussian_rasterization'):
        pip('--no-build-isolation', '.', cwd=mip / 'submodules' / 'diff-gaussian-rasterization', env=build_env())
    else:
        print('  have diff_gaussian_rasterization')
    if args.viewer_only:
        return
    if args.force or not importable('mmcv._ext'): # PyPI has only the source of mmcv 2.1.0; built here against the env's torch
        clone(MMCV[0], TM / 'mmcv', MMCV[1])
        pip('--no-build-isolation', '.', cwd=TM / 'mmcv', env=dict(build_env(), MMCV_WITH_OPS='1'))
    else:
        print('  have mmcv')


def apply_patches():
    for src in sorted(PATCH.iterdir()):
        if not (TM / src.name).is_dir():
            print('  WARNING: third_modules/%s is missing, its patch is not applied' % src.name)
            continue
        shutil.copytree(src, TM / src.name, dirs_exist_ok=True)
        for sh in (TM / src.name).rglob('*.sh'):
            sh.chmod(sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        print('  patched third_modules/' + src.name)


def step_modules(args):
    for name, (url, commit) in MODULES.items():
        clone(url, TM / name, commit)
    apply_patches()
    constraints = ['-c', ROOT / 'constraints.txt']
    if args.force or not importable('segment_anything'):
        pip('--no-build-isolation', *constraints, '.', cwd=TM / 'segment-anything')
    if args.force or not importable('intrinsic'):
        pip('--no-build-isolation', *constraints, '.', cwd=TM / 'Intrinsic')
    if args.force or not importable('flame_solver'): # RealDenseFace's CUDA Gauss-Newton solver
        # not editable: the env's setuptools 60 has no PEP 660 hook, and pip >= 25 dropped the old 'setup.py develop' path
        pip('--no-build-isolation', '.', cwd=TM / 'RealDenseFace' / 'cuda_extensions' / 'flame_solver', env=build_env())


def step_weights(args):
    for rel, url, size in WEIGHTS:
        download(url, TM / rel, size)
    for file_id, is_zip, members in DRIVE_WEIGHTS:
        todo = {k: TM / v for k, v in members.items() if not (TM / v).is_file()}
        if not todo:
            for v in members.values():
                print('  have ' + str(Path('third_modules') / v))
            continue
        if not is_zip:
            gdown(file_id, todo[''])
            continue
        z = TM / ('_drive_%s.zip' % file_id)
        if gdown(file_id, z):
            missing = unzip_members(z, todo)
            if missing:
                print('  WARNING: not in the downloaded zip: ' + ', '.join(missing))
            else:
                z.unlink()


def comfy_python():
    return COMFY_ROOT / 'python_embeded' / 'python.exe' if WIN else COMFY_ROOT / 'venv' / 'bin' / 'python'


def step_comfyui(args):
    # the layout run_scail2.py drives: <COMFY_ROOT>/ComfyUI and ComfyUI's own python (python_embeded/ on Windows, venv/ on Linux).
    # its packages differ from the pipeline's, so it does not share the conda env
    clone(COMFYUI[0], COMFY_ROOT / 'ComfyUI', COMFYUI[1])
    cpy = comfy_python()
    if not cpy.is_file():
        conda = os.environ.get('CONDA_EXE') or shutil.which('conda')
        if not conda:
            sys.exit('  ERROR: conda not found (needed for ComfyUI\'s python 3.12)')
        run([conda, 'create', '-y', '-p', COMFY_ROOT / ('python_embeded' if WIN else 'venv'), 'python=3.12', 'pip'])
    if args.force or not importable('torch', cpy):
        pip('torch', 'torchvision', 'torchaudio', '--index-url', TORCH_INDEX, python=cpy)
    if args.force or not (importable('av', cpy) and importable('aiohttp', cpy) and importable('safetensors', cpy)):
        pip('-r', COMFY_ROOT / 'ComfyUI' / 'requirements.txt', python=cpy)
    run([cpy, '-c', 'import torch, av; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| av", av.__version__)'])
    for rel, (src, size) in COMFY_MODELS.items():
        download(HF + src + '/' + rel.split('/')[-1], COMFY_ROOT / 'ComfyUI' / 'models' / rel, size)
    if 'SCAIL2_COMFY_ROOT' not in os.environ:
        print('  ComfyUI is in %s' % COMFY_ROOT)


def step_comfyui_test(args):
    import json
    port, cpy = 8199, comfy_python()
    log_path = COMFY_ROOT / 'install_test.log'
    print('  ComfyUI on port %d (log: %s)' % (port, log_path))
    proc = subprocess.Popen([str(cpy), str(Path('ComfyUI') / 'main.py'), '--disable-auto-launch', '--port', str(port)],
                            cwd=str(COMFY_ROOT), stdout=open(log_path, 'w'), stderr=subprocess.STDOUT)
    get = lambda p: json.load(urllib.request.urlopen('http://127.0.0.1:%d%s' % (port, p), timeout=60))
    try:
        for _ in range(300):
            try:
                get('/system_stats')
                break
            except (urllib.error.URLError, OSError):
                if proc.poll() is not None:
                    sys.exit('  ERROR: ComfyUI exited, see ' + str(log_path))
                time.sleep(1)
        print('  device: ' + get('/system_stats')['devices'][0]['name'])
        bad = 0
        for node in ['WanSCAILToVideo', 'SCAIL2ColoredMask', 'SAM3_Detect', 'SAM3_VideoTrack', 'SAM3_TrackToMask',
                     'ComfyMathExpression', 'ComfySwitchNode', 'ResizeImageMaskNode', 'CreateVideo', 'GetVideoComponents']:
            ok = node in get('/object_info/' + node)
            bad += not ok
            print('  %-5s node %s' % ('ok' if ok else 'FAIL', node))
        # the loaders list what they see under models/: the names the SCAIL-2 graph asks for must be among them
        for loader, field, name in [('UNETLoader', 'unet_name', 'wan2.1_14B_SCAIL_2_fp8_scaled.safetensors'),
                                    ('LoraLoaderModelOnly', 'lora_name', 'wan2.1_SCAIL_2_DPO_lora_bf16.safetensors'),
                                    ('LoraLoaderModelOnly', 'lora_name', 'lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors'),
                                    ('CheckpointLoaderSimple', 'ckpt_name', 'sam3.1_multiplex_fp16.safetensors'),
                                    ('VAELoader', 'vae_name', 'Wan2_1_VAE_bf16.safetensors'),
                                    ('CLIPVisionLoader', 'clip_name', 'clip_vision_h.safetensors'),
                                    ('CLIPLoader', 'clip_name', 'umt5_xxl_fp8_e4m3fn_scaled.safetensors')]:
            ok = name in get('/object_info/' + loader)[loader]['input']['required'][field][0]
            bad += not ok
            print('  %-5s model %s' % ('ok' if ok else 'FAIL', name))
    finally:
        proc.terminate()
    if bad:
        sys.exit('  ERROR: ComfyUI test failed')
    print('  ComfyUI test passed')


def missing_human_models(viewer_only):
    return [(rel, src) for rel, src, viewer in HUMAN_MODELS if (viewer or not viewer_only) and not (HM / rel).is_file()]


def step_human_models(args):
    # SMFLIX: ours
    smflix = HM / 'smflix' / 'SMFLIX_NEUTRAL.npz'
    if smflix.is_file():
        print('  have ' + str(smflix))
    else:
        z = TM / '_smflix.zip'
        if gdown(SMFLIX_ZIP_ID, z) and not unzip_members(z, {'SMFLIX_NEUTRAL.npz': smflix}):
            z.unlink()
    # SMPL-X / FLAME / MANO files: from our human_model_files.zip, unless --no_human_models_zip (then they are placed by hand)
    wanted = {'human_model_files/' + rel: HM / rel for rel, _ in missing_human_models(args.viewer_only) if not rel.startswith('smflix/')}
    if not args.viewer_only and not (TM / RDF_FLAME[0]).is_file():
        wanted[RDF_FLAME[0]] = TM / RDF_FLAME[0]
    if wanted and HUMAN_MODELS_ZIP_ID and not args.no_human_models_zip:
        print('  %d SMPL-X / FLAME / MANO files are missing: downloading human_model_files.zip.\n'
              '  Using them means accepting the licenses at %s, %s and %s.' % (len(wanted), SMPLX_URL, FLAME_URL, MANO_URL))
        z = TM / '_human_model_files.zip'
        if gdown(HUMAN_MODELS_ZIP_ID, z):
            left = unzip_members(z, wanted)
            if not left:
                z.unlink()
    missing = missing_human_models(args.viewer_only)
    if missing:
        print('  MISSING human model files. Register at the sites below, download them and place them here:')
        for rel, src in missing:
            print('    %-55s <- %s' % (HM / rel, src))
    if not args.viewer_only and not (TM / RDF_FLAME[0]).is_file():
        print('  MISSING (RealDenseFace): %s <- %s' % (TM / RDF_FLAME[0], RDF_FLAME[1]))


def step_motions(args):
    todo = [m for m in MOTIONS if not (MOTION_DIR / m).is_dir()]
    if not todo:
        print('  have ' + ', '.join(MOTIONS))
        return
    z = MOTION_DIR / 'motions.zip'
    if not gdown(MOTIONS_ZIP_ID, z): # says where to get the file by hand
        print('    then unzip it into %s' % MOTION_DIR)
        return
    with zipfile.ZipFile(z) as f:
        f.extractall(MOTION_DIR)
    z.unlink()
    for m in todo:
        print('  %s %s' % ('have' if (MOTION_DIR / m).is_dir() else 'MISSING', m))


def step_avatars(args):
    avatars = ROOT / 'avatars'
    if avatars.is_dir() and any(avatars.glob('*/snapshot_*.pth')):
        print('  have ' + str(avatars))
        return
    z = ROOT / '_avatars.zip'
    if not gdown(AVATARS_ZIP_ID, z):
        return
    with zipfile.ZipFile(z) as f:
        top = {n.split('/')[0] for n in f.namelist()}
        f.extractall(ROOT if top == {'avatars'} else avatars) # each avatar ends up at avatars/<subject_id>/snapshot_<epoch>.pth
    z.unlink()
    print('  avatars: ' + ', '.join(sorted(p.parent.name for p in avatars.glob('*/snapshot_*.pth'))))


def step_links(args):
    HM.mkdir(parents=True, exist_ok=True)
    for link, target in LINKS.items():
        if not args.viewer_only or link in VIEWER_LINKS:
            make_link(ROOT / link, TM / target)


def step_check(args):
    """Report what is there. Returns the number of missing items."""
    bad = 0
    def report(ok, what):
        nonlocal bad
        bad += not ok
        print('  %-7s %s' % ('ok' if ok else 'MISSING', what))
    packages = ['torch', 'pytorch3d', 'diff_gaussian_rasterization', 'dearpygui', 'scipy', 'kornia', 'lpips', 'chumpy']
    if not args.viewer_only:
        packages += ['mmcv', 'mmdet', 'segment_anything', 'intrinsic', 'flame_solver', 'torchgeometry', 'ultralytics', 'lightning']
    for name in packages:
        report(importable(name), 'python package ' + name)
    if not args.viewer_only:
        report(ffmpeg_works(), 'ffmpeg and ffprobe on PATH (LivePortrait)')
    for rel, src, viewer in HUMAN_MODELS:
        if viewer or not args.viewer_only:
            report((HM / rel).is_file(), 'third_modules/human_model_files/%s%s' % (rel, '' if (HM / rel).is_file() else '   <- ' + src))
    for link in (VIEWER_LINKS if args.viewer_only else LINKS):
        report((ROOT / link).is_dir(), 'link ' + link)
    if args.viewer_only:
        report(any((ROOT / 'avatars').glob('*/snapshot_*.pth')), 'avatars/<subject_id>/snapshot_<epoch>.pth')
    else:
        for name in MODULES:
            report((TM / name).is_dir(), 'third_modules/' + name)
        for src in sorted(p for p in PATCH.rglob('*') if p.is_file()):
            rel = src.relative_to(PATCH)
            if (TM / rel).is_file() and (TM / rel).read_bytes().replace(b'\r\n', b'\n') == src.read_bytes().replace(b'\r\n', b'\n'):
                continue
            report(False, 'patch not applied: third_modules/%s' % rel.as_posix())
        for rel, _, size in WEIGHTS:
            report((TM / rel).is_file() and (size is None or (TM / rel).stat().st_size == size), 'third_modules/' + rel)
        for _, _, members in DRIVE_WEIGHTS:
            for rel in members.values():
                report((TM / rel).is_file(), 'third_modules/' + rel)
        report((TM / RDF_FLAME[0]).is_file(), 'third_modules/%s%s' % (RDF_FLAME[0], '' if (TM / RDF_FLAME[0]).is_file() else '   <- ' + RDF_FLAME[1]))
        report(comfy_python().is_file(), 'ComfyUI python: ' + str(comfy_python()))
        for rel, (_, size) in COMFY_MODELS.items():
            path = COMFY_ROOT / 'ComfyUI' / 'models' / rel
            report(path.is_file() and path.stat().st_size == size, 'ComfyUI/models/' + rel)
        for m in MOTIONS:
            report((MOTION_DIR / m).is_dir(), 'preprocess/tools/prepare_training_video_generation/' + m)
    print('\n  everything is in place.' if not bad else '\n  %d item(s) missing: see above.' % bad)
    return bad


STEPS = [ # (name, function, part of the full install, part of --viewer_only)
    ('env', step_env, True, True),
    ('cuda_ext', step_cuda_ext, True, True),
    ('modules', step_modules, True, False),
    ('weights', step_weights, True, False),
    ('comfyui', step_comfyui, True, False),
    ('human_models', step_human_models, True, True),
    ('motions', step_motions, True, False),
    ('avatars', step_avatars, False, True),
    ('links', step_links, True, True),
    ('check', step_check, True, True),
    ('comfyui_test', step_comfyui_test, False, False),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--viewer_only', action='store_true', help='install only what avatar/main/viewer.py needs')
    ap.add_argument('--steps', nargs='+', choices=[s[0] for s in STEPS], help='run only these steps, in the order of --list')
    ap.add_argument('--list', action='store_true', help='show the steps and exit')
    ap.add_argument('--force', action='store_true', help='rebuild / reinstall python packages that are already there')
    ap.add_argument('--no_human_models_zip', action='store_true',
                    help='do not download the SMPL-X / FLAME / MANO files: place them yourself (README, "Human model files")')
    args = ap.parse_args()
    if args.list:
        for name, _, full, viewer in STEPS:
            print('%-13s %s' % (name, 'default' if full else 'default with --viewer_only' if viewer else 'only with --steps'))
        return
    if sys.version_info[:2] != (3, 10):
        print('WARNING: this is python %d.%d; the pipeline was developed with python 3.10.' % sys.version_info[:2])
    TM.mkdir(exist_ok=True)
    selected = [s for s in STEPS if (s[0] in args.steps if args.steps else s[3] if args.viewer_only else s[2])]
    bad = 0
    for i, (name, fn, _, _) in enumerate(selected, 1):
        log('[%d/%d] %s' % (i, len(selected), name))
        bad += fn(args) or 0
    log('done' if not bad else 'done, with missing items (see the report above)')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
