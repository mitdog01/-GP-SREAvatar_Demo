"""The whole pipeline for a list of subjects, one GPU per process. Every subject is preprocessed first
(run_captured.py -> run_generated_face.py -> run_generated_scail.py), then the preprocessed ones are trained with
avatar/main/train_all.py. A stage whose last output is already there is not called at all. A failed stage skips the
rest of its subject, and the next subject still runs. Summary lines go to logs/run_all_gpu<N>.log.
Windows: MSVC (vcvars64) is loaded before run_generated_face.py, whose HyPlaneHead ops build at run time.
Linux: CPATH / LIBRARY_PATH get the env's CUDA targets/, which the run-time JIT builds (nvdiffrast) read.
Each GPU gets its own ComfyUI port (SCAIL2_PORT) and sapiens staging folders (SAPIENS_RUN_ID).

subjects_gpu<N>.txt (at the repo root): the absolute path of one subject directory per line, blank lines and '#' lines
ignored. The subject id is the last path component, and it must be unique: the drivers link the path to
preprocess/data/subjects/<id> and every output is keyed by it. A subject may be in only one GPU's list.

Usage (from anywhere, with the conda env active):
    python run_all.py --gpu 0 [--list subjects_gpu0.txt] [--only {preprocess,train}] [--dry_run]
"""
import os
import os.path as osp
import sys
import time
import shutil
import argparse
import subprocess
from glob import glob

REPO = osp.dirname(osp.abspath(__file__))
TOOLS = osp.join(REPO, 'preprocess', 'tools')
SUBJECT_ROOT = osp.join(REPO, 'preprocess', 'data', 'subjects').replace('\\', '/')

sys.path.insert(0, osp.join(REPO, 'avatar', 'main'))
from train_all import PREPROCESS_DONE

PREPROCESS = ['run_captured.py', 'run_generated_face.py', 'run_generated_scail.py']

LOG_PATH = None

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, required=True)
    parser.add_argument('--list', type=str, default=None)
    parser.add_argument('--only', type=str, choices=['preprocess', 'train'], default=None)
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    if args.list is None:
        args.list = osp.join(REPO, 'subjects_gpu' + args.gpu + '.txt')
    args.list = osp.abspath(args.list)
    return args

def read_list(path):
    # the drivers split root_path with '/'
    subject_paths = []
    with open(path) as f:
        for line in f:
            line = line.strip().replace('\\', '/').rstrip('/')
            if line and not line.startswith('#') and line not in subject_paths:
                subject_paths.append(line)
    return subject_paths

def check_subjects(subject_paths, list_path):
    errors = []
    subject_ids = [osp.basename(x) for x in subject_paths]
    for path, subject_id in zip(subject_paths, subject_ids):
        if not osp.isabs(path) or not osp.isdir(path):
            errors.append('not an absolute path to a directory: ' + path)
            continue
        # run_captured.py [A0] crops any png at the top of the subject directory into captured/images/0.png
        if not osp.isfile(osp.join(path, 'captured', 'images', '0.png')) and not glob(osp.join(path, '*.png')):
            errors.append('not found: ' + path + '/captured/images/0.png (and no png to crop)')
        # the drivers link only when preprocess/data/subjects/<id> is missing, so a link to another directory would stay
        link = osp.join(SUBJECT_ROOT, subject_id)
        if osp.exists(link) and osp.normcase(osp.realpath(link)) != osp.normcase(osp.realpath(path)):
            errors.append(link + ' is ' + osp.realpath(link) + ', not ' + path)
    for subject_id in sorted(set(x for x in subject_ids if subject_ids.count(x) > 1)):
        errors.append('two paths with the same subject id: ' + subject_id)
    # two GPUs on one subject would write into the same directories
    for other in glob(osp.join(osp.dirname(list_path), 'subjects_gpu*.txt')):
        if osp.normcase(other) == osp.normcase(list_path):
            continue
        for subject_id in sorted(set(subject_ids) & set(osp.basename(x) for x in read_list(other))):
            errors.append('also in ' + other + ': ' + subject_id)
    return errors

def captured_done(path):
    # the last stages of run_captured.py: captured_sr's unwrap, then one captured_sr box per captured part crop box
    if not osp.isfile(osp.join(path, 'captured_sr', 'smplx_optimized', 'smplx_texture_inpaint.png')):
        return False
    if not osp.isfile(osp.join(path, 'captured', 'parts_crop', '0_vis.png')):
        return False
    n_crop = len(glob(osp.join(path, 'captured', 'parts_crop', 'bbox', '*.json')))
    n_sr = len(glob(osp.join(path, 'captured_sr', 'parts_crop_sr', '*', 'bbox', '*.json')))
    return n_crop == n_sr

def stage_done(path, script):
    if script == 'run_captured.py':
        return captured_done(path)
    return all(osp.exists(osp.join(path, x)) for x in PREPROCESS_DONE[script])

def trained(subject_id):
    return osp.isfile(osp.join(REPO, 'avatar', 'output', 'model_dump', subject_id, 'snapshot_4.pth'))

def log(msg):
    print(msg, flush=True)
    if LOG_PATH is not None:
        with open(LOG_PATH, 'a') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg.strip('\n') + '\n')

def setup_env(gpu):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    # runs on two GPUs at once must not share a ComfyUI server or the sapiens wrappers' input/, output_*/ folders
    os.environ.setdefault('SCAIL2_PORT', str(8188 + int(gpu)))
    os.environ.setdefault('SAPIENS_RUN_ID', '_gpu' + gpu)
    # conda keeps the CUDA headers / libs under targets/, which activation only hands to CFLAGS
    targets = osp.join(sys.prefix, 'targets', 'x86_64-linux')
    if os.name != 'nt' and osp.isdir(targets):
        for key, value in (('CPATH', osp.join(targets, 'include')),
                           ('LIBRARY_PATH', osp.join(targets, 'lib') + ':' + osp.join(sys.prefix, 'lib'))):
            os.environ[key] = value + (':' + os.environ[key] if os.environ.get(key) else '')

def load_msvc():
    # HyPlaneHead's custom_ops.py looks for cl.exe on PATH, then only under "Program Files (x86)", and does so before it
    # looks at its cached build
    if shutil.which('cl') is not None:
        return
    vswhere = osp.join(os.environ.get('ProgramFiles(x86)', 'C:\\Program Files (x86)'), 'Microsoft Visual Studio', 'Installer', 'vswhere.exe')
    if not osp.isfile(vswhere):
        log('[ERROR] vswhere.exe not found - is Visual Studio installed?')
        sys.exit(1)
    vs_path = subprocess.run([vswhere, '-products', '*', '-latest', '-property', 'installationPath'],
                             capture_output=True, text=True).stdout.strip()
    vcvars = osp.join(vs_path, 'VC', 'Auxiliary', 'Build', 'vcvars64.bat')
    if not osp.isfile(vcvars):
        log('[ERROR] vcvars64.bat not found under ' + vs_path)
        sys.exit(1)
    vcvars_ver = os.environ.get('SREAVATAR_VCVARS_VER', '')
    log('loading MSVC' + (' toolset ' + vcvars_ver if vcvars_ver else '') + ': ' + vcvars)
    out = subprocess.run('"' + vcvars + '"' + (' -vcvars_ver=' + vcvars_ver if vcvars_ver else '') + ' >nul && set',
                         shell=True, capture_output=True, text=True)
    if out.returncode != 0:
        log('[ERROR] vcvars64.bat failed')
        sys.exit(1)
    # vcvars64 prepends its toolchain to PATH: append it instead, so the conda env's python stays first
    old_path = os.environ['PATH'].split(os.pathsep)
    for line in out.stdout.splitlines():
        key, sep, value = line.partition('=')
        if not key or not sep:
            continue
        if key.upper() == 'PATH':
            value = os.pathsep.join(old_path + [x for x in value.split(os.pathsep) if x and x not in old_path])
        os.environ[key] = value
    log('using cl.exe: ' + str(shutil.which('cl')))

def run(cmd, cwd, dry_run):
    log('[run ] ' + ' '.join(cmd[1:]))
    if dry_run:
        return True
    return subprocess.run(cmd, cwd=cwd).returncode == 0

def main():
    global LOG_PATH
    args = parse_args()
    if not osp.isfile(args.list):
        print('[ERROR] no subject list: ' + args.list)
        sys.exit(1)
    if not args.dry_run:
        os.makedirs(osp.join(REPO, 'logs'), exist_ok=True)
        LOG_PATH = osp.join(REPO, 'logs', 'run_all_gpu' + args.gpu + '.log')
        setup_env(args.gpu)
    log('gpu %s, list %s%s' % (args.gpu, args.list, ', dry run' if args.dry_run else ''))

    # [1]
    subject_paths = read_list(args.list)
    if not subject_paths:
        log('[ERROR] no subjects in ' + args.list)
        sys.exit(1)
    errors = check_subjects(subject_paths, args.list)
    if errors:
        for x in errors:
            log('[ERROR] ' + x)
        sys.exit(1)

    # [2]
    failed = []
    if args.only != 'train':
        for path in subject_paths:
            log('\n===== ' + osp.basename(path) + ' : preprocess =====')
            for script in PREPROCESS:
                if stage_done(path, script):
                    log('[skip] ' + script)
                    continue
                if script == 'run_generated_face.py' and os.name == 'nt' and not args.dry_run:
                    load_msvc()
                if not run([sys.executable, script, '--root_path', path], TOOLS, args.dry_run):
                    log('[fail] ' + script + ' --root_path ' + path)
                    failed.append(osp.basename(path) + ' (' + script + ')')
                    break

    # [3]
    if args.only != 'preprocess':
        log('\n===== train =====')
        train_ids = []
        for path in subject_paths:
            subject_id = osp.basename(path)
            # train_all.py checks the face / scail outputs only, not captured. a dry run of the default mode has not
            # preprocessed anything yet
            missing = [x for x in PREPROCESS if not stage_done(path, x)]
            if missing and (args.only == 'train' or not args.dry_run):
                log('[skip] preprocess incomplete: ' + subject_id + ' (' + ', '.join(missing) + ')')
            elif trained(subject_id):
                log('[skip] already trained: ' + subject_id)
            else:
                train_ids.append(subject_id)
        if train_ids:
            cmd = [sys.executable, osp.join(REPO, 'avatar', 'main', 'train_all.py'), '--subject_ids'] + train_ids + ['--gpu', args.gpu]
            if not run(cmd, REPO, args.dry_run):
                log('[fail] train_all.py')
            if not args.dry_run:
                failed += [x + ' (train)' for x in train_ids if not trained(x)]

    if args.dry_run:
        return
    subject_ids = [osp.basename(x) for x in subject_paths]
    log('\n===== summary =====')
    log('preprocessed: ' + ' '.join(osp.basename(x) for x in subject_paths if all(stage_done(x, s) for s in PREPROCESS)))
    log('trained:      ' + ' '.join(x for x in subject_ids if trained(x)))
    log('failed:       ' + ', '.join(failed))
    sys.exit(1 if failed else 0)

if __name__ == '__main__':
    main()