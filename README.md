# SRE-Avatar: High-Fidelity Expressive 3D Gaussian Avatars from a Single Image

[![ProjectPage](https://img.shields.io/badge/-Project%20Page-lightgrey?logo=Google%20Chrome&color=informational&logoColor=white)](https://xrlabku.webflow.io/papers/sreavatar)
[![Paper](https://img.shields.io/badge/-Paper-blue)](https://doi.org/10.3390/app162312073)
[![Youtube](https://img.shields.io/badge/-Youtube-red?logo=youtube&logoColor=white)](https://youtu.be/uNoC92_ulhk)

<p align="center">
  <img src="assets/teaser.png" alt="teaser" width="70%">
</p>

This repository holds the full pipeline of the paper: from one image of a person to an animatable 3D Gaussian avatar.

| Stage | What it does | Entry point |
|---|---|---|
| 1. Generation and preprocessing | Fits the body and head model to the image, super-resolves it, generates the synthetic face and body frames and fits every frame | `run_all.py` (`preprocess/tools/`) |
| 2. Avatar training | Trains the avatar on the real image and the synthetic frames | `run_all.py` (`avatar/main/train.py`) |
| 3. Motion preprocessing | Turns a driving video into per-frame pose parameters | `pose_track/run.py` |
| Viewer | Plays a trained avatar with a motion, interactively | `avatar/main/viewer.py` |
| Metrics | FA, FG and UFG image metrics of the paper | `eval/eval.py` |
| Dataset | ExTalkBody, the benchmark of the paper, on request | [DATASET.md](DATASET.md) |

To only look at the trained example avatars, see [Viewer only](#viewer-only): a small install.

## Install

Windows and Linux, with an NVIDIA GPU. Install these first:

- [conda](https://www.anaconda.com/download) and [git](https://git-scm.com/downloads)
- Windows: [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with the "Desktop development with C++" workload, and [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive)
- Linux: a C++ compiler. For `--viewer_only` also [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive): the full install brings its own in the conda env, the viewer-only env does not

Then choose one of two installs. Run the installer from the repository folder: it creates the conda env `sreavatar` and does everything inside it, except for the [SMFLIX files](#smflix-files), which you download yourself.

| Install | Command | Installs | Disk | Needs first |
|---|---|---|---|---|
| [Viewer only](#viewer-only) | `install.bat --viewer_only` / `./install.sh --viewer_only` | The viewer and the example avatars | small | the [SMFLIX files](#smflix-files) (the model file only) |
| [Full pipeline](#full-pipeline) | `install.bat` / `./install.sh` | Everything, to make avatars from your own images | about 100 GB of weights and models | a [Hugging Face token](#hugging-face-token) and the [SMFLIX files](#smflix-files) |

### Viewer only

To look at the trained example avatars. No Hugging Face account is needed.

```
install.bat --viewer_only        # Windows
./install.sh --viewer_only       # Linux
```

Then place `SMFLIX_NEUTRAL.npz` as described in [SMFLIX files](#smflix-files), and go to [Viewer](#viewer).

### Full pipeline

The Sapiens pose model is gated on [Hugging Face](https://huggingface.co), so the installer needs a token. Get it as described [below](#hugging-face-token), set it in the terminal and run the installer:

```
set HF_TOKEN=hf_...              # Windows (cmd)
install.bat

export HF_TOKEN=hf_...           # Linux
./install.sh
```

Then place the two [SMFLIX files](#smflix-files). Preprocessing does not run without them.

#### Hugging Face token

With an account, accept the terms of the model at [noahcao/sapiens-pose-coco](https://huggingface.co/noahcao/sapiens-pose-coco) (access is granted at once) and create a token with read access at [settings/tokens](https://huggingface.co/settings/tokens). That token is `HF_TOKEN`.

The token is only read from the environment, so it has to be set again in a new terminal. Instead, `huggingface-cli login` (available once the env exists) saves it for good, and the installer reads it from there. Without a token, the weights step stops at the Sapiens pose model and says what to do.

### SMFLIX files

The installer does not download the files of [SMFLIX](https://github.com/XRLab-KU/SMFLIX). They are distributed as two password-protected zips, and the password is given on request. You download and unzip them yourself:

1. Open the [SMFLIX project page](https://xrlabku.webflow.io/papers/smflix) and fill in its [data request form](https://docs.google.com/forms/d/e/1FAIpQLSds_IIsLQ1-ORhYdzu3EPJWA6nBTSKblAz0P3-tSvx-s0uiUA/viewform). The request is reviewed, and the password is then sent to you by email.
2. Download the two zips from the links in the [Installation section of the SMFLIX repository](https://github.com/XRLab-KU/SMFLIX#installation), and unzip them with the password.
3. Place the files below. The folders exist once the installer has run, so run the installer first.

| File | From | Place it at | Needed by |
|---|---|---|---|
| `SMFLIX_NEUTRAL.npz` | the SMFLIX zip | `third_modules/human_model_files/smflix/SMFLIX_NEUTRAL.npz` | viewer only and full pipeline |
| `smflixnet.pt` | the SMFLIXNet zip | `third_modules/SMFLIX/pretrained_models/smflixnet.pt` | full pipeline |

The other files of the SMFLIX zip (`smflix_texture.png`, `smflix_uv.npz`) are not used here.

4. Check that they are found: `python install.py --steps check` (with `--viewer_only` after a viewer-only install). Until they are placed, the installer and the check report them as missing.

### Steps

The installer runs in steps, and every step can be run again: what is already there is kept.

```
conda activate sreavatar
python install.py --list             # the steps
python install.py --steps check      # what is installed and what is missing
python install.py --steps weights    # run chosen steps again
```

| Step | What it does |
|---|---|
| `env` | Python packages, and FFmpeg for LivePortrait (from the conda env; on Windows installed into it when `ffmpeg` is not on PATH) |
| `cuda_ext` | Builds pytorch3d, diff-gaussian-rasterization and mmcv (CUDA ops) for this PC |
| `modules` | Clones the third-party repositories at pinned commits into `third_modules/`, then copies `third_modules_patch/` on top |
| `weights` | Checkpoints of the third-party modules (about 65 GB), except `smflixnet.pt` (see [SMFLIX files](#smflix-files)) |
| `comfyui` | ComfyUI with its own Python and the SCAIL-2 models (about 28 GB) |
| `human_models` | The SMPL-X / FLAME / MANO files (see below) |
| `motions` | The driving motions of the synthetic-data generation |
| `avatars` | The trained example avatars (with `--viewer_only`, or `--steps avatars`) |
| `links` | Links from the code folders into `third_modules/` |
| `check` | The report |

To use a ComfyUI that is already installed, set `SCAIL2_COMFY_ROOT` to its folder and skip the `comfyui` step.

### Human model files

The code reads files of [SMPL-X](https://smpl-x.is.tue.mpg.de), [FLAME](https://flame.is.tue.mpg.de) and [MANO](https://mano.is.tue.mpg.de). Using them means accepting the license of each. There are two ways to get them:

- **Automatic.** The installer downloads our `human_model_files.zip` and puts every file in place. Nothing to do.
- **By hand.** Register at the three sites, download the files and place them as below. Run the installer with `--no_human_models_zip` so that it does not download the zip.

`python install.py --steps check` lists what is missing and where each file comes from. They go here:

```
third_modules/human_model_files/
├── smflix/SMFLIX_NEUTRAL.npz               # placed by hand: see SMFLIX files
├── smplx/SMPL-X__FLAME_vertex_ids.npy
├── smplx/MANO_SMPLX_vertex_ids.pkl
├── smplx/smplx_flip_correspondences.npz
├── mano/MANO_RIGHT.pkl
├── mano/MANO_LEFT.pkl
├── flame/FLAME_NEUTRAL.pkl                 # FLAME 2020, the neutral model
├── flame/flame_static_embedding.pkl
├── flame/flame_dynamic_embedding.npy
├── flame/2019/generic_model.pkl            # FLAME 2019
└── flame/FLAME_masks.pkl
```

The full pipeline also needs FLAME 2023 at `third_modules/RealDenseFace/weights/flame/flame2023.pkl` (in the zip as well).

## 1 and 2. From an image to an avatar

Make one folder per subject and put the image in it as a single `.png`. The folder name is the subject id, so it has to be unique.

```
/data/subjects/alice/            # Windows: D:\data\subjects\alice\
└── alice.png
```

Keep the subject folders outside `preprocess/data/subjects/` and `avatar/data/subjects/`: the pipeline makes links to them there. Preprocessing writes its outputs into the subject folder itself.

Create `subjects_gpu0.txt` at the repository root with the absolute paths of the subject folders, one per line. Blank lines and `#` lines are ignored. The file is local to each machine and is not in git.

```
# subjects_gpu0.txt
/data/subjects/alice
/data/subjects/bob
```

On Windows the lines are paths like `D:\data\subjects\alice`. For a single subject, `echo D:\data\subjects\alice>subjects_gpu0.txt` in cmd writes the file.

Then check the list with a dry run, and start:

```
conda activate sreavatar
python run_all.py --gpu 0 --dry_run
python run_all.py --gpu 0
```

This preprocesses every subject, then trains every preprocessed subject. A stage whose output is already there is skipped, so a stopped run continues where it stopped. A subject that fails is reported and the next one still runs. Summary lines go to `logs/run_all_gpu0.log`.

| Option | Effect |
|---|---|
| `--list FILE` | Another subject list (default `subjects_gpu<N>.txt`) |
| `--only preprocess` / `--only train` | One of the two halves |
| `--dry_run` | Print what would run |

For two GPUs, make `subjects_gpu0.txt` and `subjects_gpu1.txt` with different subjects and start one `run_all.py` per GPU.

### What the stages are

Preprocessing writes into the subject folder (`captured/`, `captured_sr/`, `generated_face_0/`, `generated_3/`, `generated_7/`).

| Script (`preprocess/tools/`) | Output |
|---|---|
| `run_captured.py` | `captured`: the image, cropped, with its masks, depth, normals, part segmentation, fitted SMFLIX parameters and unwrapped texture. `captured_sr`: the same for the super-resolved image, plus the super-resolved part crops |
| `run_generated_face.py` | `generated_face_0`: face frames of head turns (LivePortrait) merged with novel head views (HyPlaneHead), and the closed-eye face patch |
| `run_generated_scail.py` | `generated_3`, `generated_7`: body frames of two driving motions (SCAIL-2 in ComfyUI), fitted per frame |

Training (`avatar/main/train.py --subject_id <id>`, run from `avatar/main/`) runs 5 epochs and writes `avatar/output/model_dump/<id>/snapshot_0.pth` to `snapshot_4.pth`, sanity renders under `avatar/output/vis/` and TensorBoard logs under `avatar/output/log/`. Its settings are in `avatar/main/config.py`.

## 3. Motion preprocessing

Put a driving video in a folder as `video.mp4`, then:

```
conda activate sreavatar
cd pose_track
python run.py --root_path /abs/path/to/motion --data_format video
```

This writes the frames to `images/`, the per-frame parameters to `smplx_init/` and a check video `smplx.mp4`. For a folder of frames (`images/0.png`, `images/1.png`, ...) use `--data_format image`.

Render an avatar with the motion into a video (written under `avatar/output/result/<id>/`):

```
cd avatar/main
python animate.py --subject_id <id> --test_epoch 4 --motion_path /abs/path/to/motion
```

## Viewer

```
conda activate sreavatar
cd avatar/main
python viewer.py
```

The viewer lists the avatars under `avatars/<id>/snapshot_4.pth` (the downloaded examples) and `avatar/output/model_dump/<id>/snapshot_4.pth` (trained here). Its motions are the fitted pose of the input image (`captured`), the folders under `demo/` (`face_demo`, `walking`), and a motion folder given with `--motion_path`.

- Left drag: orbit
- Right drag: pan
- Wheel: zoom

Switch avatars in AVATAR and choose a motion in PLAY, then press Play.

<p>
  <img src="assets/viewer_controls.gif" alt="viewer controls" width="49%">
  <img src="assets/viewer_avatar_motion.gif" alt="avatar and motion" width="49%">
</p>

## Dataset

ExTalkBody v1.0, the benchmark of the paper (16 clips, 14 subjects, 12,832 frames at 1920 × 1080, with SMFLIX parameters, keypoints and masks), is given on request. See [DATASET.md](DATASET.md) for what it holds and how to request it.

## Evaluation metrics

`eval/` holds the image metrics of the paper: full-area (FA), foreground-normalized (FG) and Union-Foreground (UFG) PSNR, SSIM, LPIPS and GMSM. UFG evaluates over the union of the ground-truth and predicted foreground masks, so it counts both missing and excessive foreground.

```
conda activate sreavatar
cd eval
python eval.py --gt gt.png --mask gt_mask.png --pred pred.png --pred_mask pred_mask.png
```

The four images have the same size and the masks are white on the person. `--save_path results.json` also writes the numbers to a file. To use the metrics from your own code, import `FA`, `FG` and `UFG` from `metric_fa.py`, `metric_fg.py` and `metric_ufg.py`.

## Citation

```
@article {heo2026sreavatar,
  title={SRE-Avatar: High-Fidelity Expressive 3D Gaussian Avatars from a Single Image},
  author={Heo, Seokhyeon and Oh, Yunseong and Cha, Youngwoon},
  journal={Applied Sciences},
  volume={16},
  number={23},
  articleno={12073},
  numpages = {29},
  year={2026},
  issue_date = {December 2026},
  month = {dec},
  publisher={MDPI},
  address = {Seoul, Korea},
  keywords = {3D Gaussian Splatting; expressive human avatar; 3D Human Avatar Reconstruction; 3D Face Reconstruction; super-resolution; digital human},
  doi = {https://doi.org/10.3390/app162312073},
  url = {https://www.mdpi.com/2076-3417/16/23/12073}
}
```

## Acknowledgements

본 프로젝트는 건국대학교 컴퓨터공학부 졸업프로젝트 결과물입니다. (2026, 졸업프로젝트 1·2)
- 팀원: 오윤성

This project is the outcome of the Graduation Project I & II (2026),
Department of Computer Science and Engineering, Konkuk University.
- Team members: Yunseong Oh

