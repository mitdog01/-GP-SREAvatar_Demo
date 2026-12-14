"""train.py for each preprocessed subject (run_all.py calls this after its preprocessing stages).

A subject is skipped when its preprocessing did not finish or when it already has snapshot_4.pth (train.py starts from
scratch into the same model_dir).

Usage (from anywhere, with the conda env active):
    python avatar/main/train_all.py --subject_ids ID [ID ...] [--gpu 0]
"""
import os
import os.path as osp
import sys
import argparse
import subprocess

REPO = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), '..', '..'))

# the last output of each preprocessing stage whose splits train.py reads: the unwrapped texture of every SCAIL-2 split
# (run_generated_scail.py) and the HyPlaneHead merge of the face split (run_generated_face.py)
PREPROCESS_DONE = {
    'run_generated_scail.py': [osp.join('generated_3', 'smplx_optimized', 'smplx_texture_inpaint.png'),
                               osp.join('generated_7', 'smplx_optimized', 'smplx_texture_inpaint.png')],
    'run_generated_face.py': [osp.join('generated_face_0', 'hyplane', '.merged')],
}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_ids', type=str, nargs='+', required=True)
    parser.add_argument('--gpu', type=str, default='0')
    return parser.parse_args()

def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    avatar_main = osp.join(REPO, 'avatar', 'main')
    summary = {'trained': [], 'done': [], 'incomplete': [], 'failed': []}

    for subject_id in args.subject_ids:
        print('\n===== ' + subject_id + ' =====')
        pre_path = osp.join(REPO, 'preprocess', 'data', 'subjects', subject_id)
        avatar_link = osp.join(REPO, 'avatar', 'data', 'subjects', subject_id)
        snapshot = osp.join(REPO, 'avatar', 'output', 'model_dump', subject_id, 'snapshot_4.pth')

        # [1]
        missing = [x for outs in PREPROCESS_DONE.values() for x in outs if not osp.exists(osp.join(pre_path, x))]
        if missing:
            print('[skip] preprocess incomplete, missing: ' + ', '.join(missing))
            summary['incomplete'].append(subject_id)
            continue

        # [2]
        if osp.exists(avatar_link):
            print('[skip] avatar link: ' + avatar_link)
        else:
            print('[run ] avatar link: ' + avatar_link + ' -> ' + pre_path)
            os.makedirs(osp.dirname(avatar_link), exist_ok=True) # avatar/data/subjects is not in the repository
            if osp.islink(avatar_link):
                os.remove(avatar_link) # a dangling link, whose target moved
            if os.name == 'nt':
                subprocess.call('mklink /J "' + avatar_link + '" "' + pre_path + '"', shell=True)
            else:
                os.symlink(osp.realpath(pre_path), avatar_link)
            if not osp.isdir(avatar_link):
                print('[fail] avatar link: ' + avatar_link)
                summary['failed'].append(subject_id)
                continue

        # [3]
        if osp.isfile(snapshot):
            print('[skip] already trained: ' + snapshot)
            summary['done'].append(subject_id)
            continue

        # [4]
        print('[run ] train.py --subject_id ' + subject_id)
        if subprocess.call([sys.executable, 'train.py', '--subject_id', subject_id], cwd=avatar_main) == 0:
            summary['trained'].append(subject_id)
        else:
            print('[fail] train.py --subject_id ' + subject_id)
            summary['failed'].append(subject_id)

    print()
    for k, v in summary.items():
        print('%-10s (%d): %s' % (k, len(v), ' '.join(v)))
    sys.exit(1 if summary['failed'] or summary['incomplete'] else 0)

if __name__ == '__main__':
    main()