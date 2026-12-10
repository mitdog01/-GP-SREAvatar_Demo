import os
import os.path as osp
import sys
import argparse
import copy
import json
import math
import shutil
import subprocess
import time
import urllib.error
import urllib.request

import av
import numpy as np
from PIL import Image

sys.path.insert(0, osp.dirname(osp.abspath(__file__))) # the embedded python of ComfyUI does not add the script dir
from base_graph import BASE_GRAPH

COMFY_ROOT = os.environ.get('SCAIL2_COMFY_ROOT', osp.join(osp.dirname(osp.abspath(__file__)), '..', '..', '..', 'third_modules', 'ComfyUI')) # install.py: comfyui
# one server per GPU: runs sharing a machine each take their own port, and their own input/output dirs, since the
# reference and video names repeat across subjects (img_to_anim, video_to_scail). 8188 keeps ComfyUI's default dirs
PORT = int(os.environ.get('SCAIL2_PORT', '8188'))
IO_SUFFIX = '' if PORT == 8188 else '_%d' % PORT
INPUT_DIR = osp.join(COMFY_ROOT, 'ComfyUI', 'input' + IO_SUFFIX)
OUTPUT_DIR = osp.join(COMFY_ROOT, 'ComfyUI', 'output' + IO_SUFFIX)
SERVER = 'http://127.0.0.1:%d' % PORT
SEG_LEN, OVERLAP = 81, 5
STEP = SEG_LEN - OVERLAP
MAX_SEG = 50 # BatchImagesNode accepts at most 50 inputs
# nodes of BASE_GRAPH that are duplicated for every chunk; loaders, text/clip-vision encoders and the reference track are shared
PER_SEG = ['213:177', '213:183', '213:184', '213:156', '213:163', '213:196', '213:197', '213:114', '213:19', '213:6']

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--video', type=str, required=True)
    parser.add_argument('--prompt', type=str, default='') # empty works as well as a detailed caption for our subjects
    parser.add_argument('--out_dir', type=str, required=True)
    parser.add_argument('--size', type=str, default='512x896') # short x long side; orientation follows the video
    parser.add_argument('--frames', type=int, default=0) # 0: whole video
    parser.add_argument('--quality', action='store_true') # 40 steps / CFG 5 instead of the LightX2V 6-step preset
    parser.add_argument('--white_bg', action='store_true') # cut the reference person out onto white before generation
    parser.add_argument('--seed', type=int, default=1)
    return parser.parse_args()

def server_alive(timeout=2):
    try:
        urllib.request.urlopen(SERVER + '/system_stats', timeout=timeout)
        return True
    except OSError:
        return False

def start_server(timeout=300):
    """Reuse a running ComfyUI; otherwise launch one headless. Returns the process only if launched here."""
    if server_alive():
        print('using ComfyUI already running at ' + SERVER)
        return None
    log_path = osp.join(COMFY_ROOT, 'scail2_server' + IO_SUFFIX + '.log')
    if os.name == 'nt':
        cmd = [osp.join(COMFY_ROOT, 'python_embeded', 'python.exe'), '-s', osp.join('ComfyUI', 'main.py'),
               '--windows-standalone-build', '--disable-auto-launch']
    else:
        cmd = [osp.join(COMFY_ROOT, 'venv', 'bin', 'python'), osp.join('ComfyUI', 'main.py'), '--disable-auto-launch']
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cmd += ['--port', str(PORT), '--input-directory', INPUT_DIR, '--output-directory', OUTPUT_DIR]
    print('launching ComfyUI (log: ' + log_path + ')')
    proc = subprocess.Popen(cmd, cwd=COMFY_ROOT, stdout=open(log_path, 'w'), stderr=subprocess.STDOUT)
    start = time.time()
    while not server_alive():
        if proc.poll() is not None:
            raise RuntimeError('ComfyUI exited with code ' + str(proc.returncode) + ', see ' + log_path)
        if time.time() - start > timeout:
            proc.kill()
            raise RuntimeError('ComfyUI did not respond within ' + str(timeout) + 's, see ' + log_path)
        time.sleep(1)
    print('ComfyUI ready in %.0fs' % (time.time() - start))
    return proc

def stop_server(proc):
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()

def chunked_frames(n):
    """Smallest frame count >= n whose chunks are all 4k+1 frames: a single chunk of up to SEG_LEN, then chunks of STEP new frames."""
    if n <= SEG_LEN:
        return (n + 2) // 4 * 4 + 1
    while (n - SEG_LEN) % STEP % 4 != 0:
        n += 1
    return n

def fit_box(src_w, src_h, width, height):
    """Where letterbox puts a src_w x src_h image inside width x height: (left, top, w, h)."""
    scale = min(width / src_w, height / src_h)
    w, h = round(src_w * scale), round(src_h * scale)
    return (width - w) // 2, (height - h) // 2, w, h

def letterbox(img, width, height, fill):
    """Fit img inside width x height without cropping; the margin is filled with fill ('edge' or an RGB tuple)."""
    px, py, w, h = fit_box(img.width, img.height, width, height)
    arr = np.asarray(img.convert('RGB').resize((w, h), Image.LANCZOS))
    pad = ((py, height - h - py), (px, width - w - px), (0, 0))
    if fill == 'edge':
        return Image.fromarray(np.pad(arr, pad, mode='edge'))
    out = np.empty((height, width, 3), dtype=np.uint8)
    out[:] = fill
    out[py:py + h, px:px + w] = arr
    return Image.fromarray(out)

def prepare_video(video_path, short, long, max_frames):
    """Letterbox the driving video to the generation size and write it to ComfyUI's input dir. The last frame is
    repeated up to a chunkable length; only the first n_keep generated frames are kept."""
    with av.open(video_path) as src:
        stream = src.streams.video[0]
        total = stream.frames or sum(1 for _ in src.demux(stream))
    with av.open(video_path) as src:
        stream = src.streams.video[0]
        fps = stream.average_rate
        width, height = (short, long) if stream.height >= stream.width else (long, short)
        n_keep = min(total, max_frames) if max_frames > 0 else total
        n_frames = chunked_frames(n_keep)
        video_name = 'scail2_drive_' + osp.splitext(osp.basename(video_path))[0] + '_%dx%d_%d.mp4' % (width, height, n_frames)
        with av.open(osp.join(INPUT_DIR, video_name), 'w') as dst:
            out = dst.add_stream('libx264', rate=fps)
            out.width, out.height, out.pix_fmt = width, height, 'yuv420p'
            out.options = {'crf': '12'}
            frames = src.decode(stream)
            for i in range(n_frames):
                if i < n_keep:
                    img = letterbox(next(frames).to_image(), width, height, (0, 0, 0))
                dst.mux(out.encode(av.VideoFrame.from_image(img)))
            dst.mux(out.encode())
    print('driving video: %d frames (%s fps) -> %d frames at %dx%d, %d kept' % (total, fps, n_frames, width, height, n_keep))
    return video_name, width, height, n_frames, n_keep

def segment_person(image_name):
    """SAM3 person mask of an image in ComfyUI's input dir, as a float array in [0, 1]."""
    g = {
        'image': {'class_type': 'LoadImage', 'inputs': {'image': image_name}},
        'sam': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': 'sam3.1_multiplex_fp16.safetensors'}},
        'text': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'human', 'clip': ['sam', 1]}},
        'detect': {'class_type': 'SAM3_Detect', 'inputs': {'model': ['sam', 0], 'image': ['image', 0], 'conditioning': ['text', 0],
                                                           'threshold': 0.5, 'refine_iterations': 2, 'individual_masks': False}},
        'mask': {'class_type': 'MaskToImage', 'inputs': {'mask': ['detect', 0]}},
        'save': {'class_type': 'SaveImage', 'inputs': {'images': ['mask', 0], 'filename_prefix': 'scail2/' + osp.splitext(image_name)[0] + '_mask'}},
    }
    return np.asarray(Image.open(run_graph(g)[0]).convert('L')).astype(np.float32) / 255.

def prepare_ref(image_path, width, height, white_bg):
    """Letterbox the reference image to the generation size. With white_bg the person is cut out onto white
    and the margin is white; otherwise the margin repeats the border pixels."""
    stem = osp.splitext(osp.basename(image_path))[0].replace(' ', '_')
    img = Image.open(image_path).convert('RGB')
    if white_bg:
        src_name = 'scail2_refsrc_' + stem + '.png'
        img.save(osp.join(INPUT_DIR, src_name))
        mask = segment_person(src_name)[..., None]
        img = Image.fromarray((np.asarray(img) * mask + 255 * (1 - mask)).round().astype(np.uint8))
    ref_name = 'scail2_ref_' + stem + ('_white' if white_bg else '') + '_%dx%d.png' % (width, height)
    letterbox(img, width, height, (255, 255, 255) if white_bg else 'edge').save(osp.join(INPUT_DIR, ref_name))
    return ref_name

def build_graph(ref_name, video_name, prompt, width, height, n_frames, turbo, seed):
    """Chain ceil((n_frames - 5) / 76) chunks: each extension anchors on the last 5 frames of the previous chunk,
    drops them from its own output and color-matches the previous chunk's last frame."""
    n_seg = 1 if n_frames <= SEG_LEN else 1 + math.ceil((n_frames - SEG_LEN) / STEP)
    if n_seg > MAX_SEG:
        raise ValueError('%d frames need %d chunks, at most %d (%d frames) are supported' % (n_frames, n_seg, MAX_SEG, SEG_LEN + STEP * (MAX_SEG - 1)))
    g = copy.deepcopy(BASE_GRAPH)
    g['30']['inputs']['image'] = ref_name
    g['155']['inputs']['file'] = video_name
    g['213:3']['inputs']['text'] = prompt
    g['213:178']['inputs']['value'] = width
    g['213:179']['inputs']['value'] = height
    g['213:172']['inputs']['value'] = turbo
    g['213:19']['inputs']['noise_seed'] = seed
    g['213:184']['inputs']['values.b'] = SEG_LEN
    g['213:177']['inputs']['length'] = min(SEG_LEN, n_frames)
    g['202']['inputs']['filename_prefix'] = 'scail2/' + time.strftime('%Y%m%d_%H%M%S')

    prev = ['213:6', 0]
    outs = [prev]
    for s in range(2, n_seg + 1):
        rename = {k: 's%d:%s' % (s, k) for k in PER_SEG}
        for k in PER_SEG:
            node = copy.deepcopy(g[k])
            node['inputs'] = {a: [rename[b[0]], b[1]] if isinstance(b, list) and b[0] in rename else b for a, b in node['inputs'].items()}
            g[rename[k]] = node
        g[rename['213:183']]['inputs']['value'] = s
        g[rename['213:177']]['inputs']['length'] = min(SEG_LEN, n_frames - STEP * (s - 1))
        g[rename['213:114']]['inputs']['previous_frames'] = prev
        g['s%d:trim' % s] = {'class_type': 'ImageFromBatch', 'inputs': {'image': [rename['213:6'], 0], 'batch_index': OVERLAP, 'length': 4096}}
        g['s%d:last' % s] = {'class_type': 'ImageFromBatch', 'inputs': {'image': prev, 'batch_index': -1, 'length': 1}}
        g['s%d:color' % s] = {'class_type': 'ColorTransfer', 'inputs': {'image_target': ['s%d:trim' % s, 0], 'image_ref': ['s%d:last' % s, 0],
                                                                       'method': 'reinhard_lab', 'source_stats': 'per_frame', 'strength': 1.0}}
        prev = ['s%d:color' % s, 0]
        outs.append(prev)
    if n_seg > 1:
        g['concat'] = {'class_type': 'BatchImagesNode', 'inputs': {'images.image%d' % i: o for i, o in enumerate(outs)}}
        g['201']['inputs']['images'] = ['concat', 0]
    print('%d frames -> %d chunk(s), %dx%d, %s' % (n_frames, n_seg, width, height, 'turbo' if turbo else 'quality'))
    return g

def run_graph(graph, poll=3, unresponsive_limit=120):
    """Queue a graph, wait for it and return the files it saved to ComfyUI's output dir."""
    req = urllib.request.Request(SERVER + '/prompt', data=json.dumps({'prompt': graph}).encode(), headers={'Content-Type': 'application/json'})
    try:
        prompt_id = json.load(urllib.request.urlopen(req))['prompt_id']
    except urllib.error.HTTPError as e:
        raise RuntimeError('ComfyUI rejected the graph: ' + e.read().decode())
    start = last_ok = time.time()
    while True:
        try:
            entry = json.load(urllib.request.urlopen(SERVER + '/history/' + prompt_id, timeout=30)).get(prompt_id)
            last_ok = time.time()
        except OSError: # the server can stall for a while under load (e.g. while loading the 704p model)
            if time.time() - last_ok > unresponsive_limit and not server_alive(timeout=10):
                raise RuntimeError('ComfyUI has not responded for %ds while running %s' % (unresponsive_limit, prompt_id))
            entry = None
        if entry and entry['status'].get('completed') is not None:
            break
        time.sleep(poll)
    if entry['status'].get('status_str') != 'success':
        errors = [m[1] for m in entry['status'].get('messages', []) if m[0] == 'execution_error']
        detail = '\n'.join('%s (%s): %s\n%s' % (e.get('node_type'), e.get('node_id'), e.get('exception_message'), ''.join(e.get('traceback', []))) for e in errors)
        raise RuntimeError('ComfyUI failed on ' + prompt_id + ':\n' + detail)
    files = [osp.join(OUTPUT_DIR, f['subfolder'], f['filename']) for node in entry['outputs'].values()
             for key in ('images', 'videos', 'gifs') for f in node.get(key, []) if f.get('type') == 'output']
    print('finished in %.0fs: %s' % (time.time() - start, files[0] if len(files) == 1 else '%d files in %s' % (len(files), osp.dirname(files[0]))))
    return files

def track_masks(video_path):
    """Track the person through the generated video with SAM3 and save one binary mask PNG per frame."""
    stem = osp.splitext(osp.basename(video_path))[0]
    shutil.copy(video_path, osp.join(INPUT_DIR, 'scail2_gen_' + stem + '.mp4'))
    g = {
        'video': {'class_type': 'LoadVideo', 'inputs': {'file': 'scail2_gen_' + stem + '.mp4'}},
        'frames': {'class_type': 'GetVideoComponents', 'inputs': {'video': ['video', 0]}},
        'sam': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': 'sam3.1_multiplex_fp16.safetensors'}},
        'text': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'human', 'clip': ['sam', 1]}},
        'track': {'class_type': 'SAM3_VideoTrack', 'inputs': {'images': ['frames', 0], 'model': ['sam', 0], 'conditioning': ['text', 0],
                                                              'detection_threshold': 0.5, 'max_objects': 1, 'detect_interval': 1}},
        'mask': {'class_type': 'SAM3_TrackToMask', 'inputs': {'track_data': ['track', 0], 'object_indices': ''}},
        'image': {'class_type': 'MaskToImage', 'inputs': {'mask': ['mask', 0]}},
        'save': {'class_type': 'SaveImage', 'inputs': {'images': ['image', 0], 'filename_prefix': 'scail2/' + stem + '_mask/mask'}},
    }
    return sorted(run_graph(g))

def save_outputs(out_dir, video_path, mask_paths, src_video, n_keep, meta):
    """Undo the letterbox (crop the margin, resize back to the driving video size), keep the first n_keep frames and write
    out_dir/{video.mp4, images/{i}.png, masks/{i}.png (0/255), meta.json}, the layout of a preprocess split."""
    if len(mask_paths) < n_keep:
        raise RuntimeError('%d masks for %d frames' % (len(mask_paths), n_keep))
    with av.open(src_video) as src:
        src_w, src_h = src.streams.video[0].width, src.streams.video[0].height
    os.makedirs(osp.join(out_dir, 'images'), exist_ok=True)
    os.makedirs(osp.join(out_dir, 'masks'), exist_ok=True)
    with av.open(video_path) as gen, av.open(osp.join(out_dir, 'video.mp4'), 'w') as dst:
        stream = gen.streams.video[0]
        meta['fps'] = float(stream.average_rate)
        px, py, w, h = fit_box(src_w, src_h, stream.width, stream.height)
        out = dst.add_stream('libx264', rate=stream.average_rate)
        out.width, out.height, out.pix_fmt = src_w, src_h, 'yuv420p'
        out.options = {'crf': '12'}
        n_images = 0
        for frame in gen.decode(stream):
            if n_images == n_keep:
                break
            img = frame.to_image().crop((px, py, px + w, py + h)).resize((src_w, src_h), Image.LANCZOS)
            img.save(osp.join(out_dir, 'images', str(n_images) + '.png'))
            dst.mux(out.encode(av.VideoFrame.from_image(img)))
            n_images += 1
        dst.mux(out.encode())
    if n_images != n_keep:
        raise RuntimeError('%d frames generated for %d' % (n_images, n_keep))
    for i, path in enumerate(mask_paths[:n_keep]):
        mask = Image.open(path).convert('L').crop((px, py, px + w, py + h)).resize((src_w, src_h), Image.BILINEAR)
        Image.fromarray((np.asarray(mask) > 127).astype(np.uint8) * 255).save(osp.join(out_dir, 'masks', str(i) + '.png'))
    meta['saved_frames'] = n_images
    with open(osp.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print('saved %d frames to %s' % (n_images, out_dir))

def main():
    args = parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if osp.isdir(osp.join(args.out_dir, 'images')) and os.listdir(osp.join(args.out_dir, 'images')):
        raise FileExistsError(osp.join(args.out_dir, 'images') + ' is not empty')
    start = time.time()
    proc = start_server()
    try:
        # [1] generation size and inputs
        short, long = [int(x) for x in args.size.split('x')]
        video_name, width, height, n_frames, n_keep = prepare_video(args.video, short, long, args.frames)
        ref_name = prepare_ref(args.image, width, height, args.white_bg)

        # [2] generate
        graph = build_graph(ref_name, video_name, args.prompt, width, height, n_frames, not args.quality, args.seed)
        video_path = run_graph(graph)[0]

        # [3] masks
        mask_paths = track_masks(video_path)

        meta = dict(vars(args), width=width, height=height, n_frames=n_frames, elapsed_sec=round(time.time() - start))
        save_outputs(args.out_dir, video_path, mask_paths, args.video, n_keep, meta)
    finally:
        stop_server(proc)

if __name__ == '__main__':
    main()
