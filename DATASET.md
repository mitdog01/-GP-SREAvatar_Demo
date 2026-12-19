# ExTalkBody dataset

ExTalkBody is the benchmark introduced in the [SRE-Avatar paper](https://doi.org/10.3390/app162312073): high-resolution, in-the-wild, full-body talking videos, annotated for evaluating expressive avatar reconstruction from a single image. It is an evaluation set and has no training split.

| | |
|---|---|
| Version | 1.0 |
| Clips | 16 |
| Subjects | 14 |
| Frames | 12,832 |
| Resolution | 1920 × 1080 |
| Frame rate | 30 or 29.97 fps (one clip at 59.94 fps) |
| Annotations | SMFLIX body–head parameters, per-frame camera, 2D whole-body keypoints, foreground masks, person and head boxes, eye and lip aperture, four facial-state frame sets |
| Download size | about 1 GB (one zip) |

## How to get it

The dataset is given on request, as one password-protected zip.

1. Open the [SRE-Avatar project page](https://xrlabku.webflow.io/papers/sreavatar) and fill in its [data request form](https://docs.google.com/forms/d/e/1FAIpQLSdwZG_veEWVN4mWRhkxEDHK9RGRF8EC__CsY1ikaa8gckK21w/viewform).
2. The request is reviewed. The download link and the password are then sent to you by email.
3. Download the zip and unzip it with the password. It unpacks to `ExTalkBody_v1.0/`.
4. Read `ExTalkBody_v1.0/README.md`. It describes every file and array, and is the reference for the dataset. This page is only a summary.

Please do not pass the link, the password or the data on to others. Ask them to fill in the form.

This form is for the dataset only. The SMFLIX files that the code needs have their own form: see [SMFLIX files](README.md#smflix-files).

## What is in it

```
ExTalkBody_v1.0/
  README.md
  CITATION.bib
  metadata/
    clips.csv            one row per clip
    state_frames.csv     eye/lip state frame sets (1,000 rows)
  annotations/<clip_id>/
    smflix_params.npz    body–head model parameters and camera
    keypoints.npz        2D whole-body keypoints
    regions.npz          person box, head box, eye and lip aperture
    mask.mp4             foreground mask
  videos/<clip_id>.mp4   15 of the 16 clips (see "Source videos")
  tools/
    load_example.py            load a clip and draw its 2D annotations
    fetch_multitalk_clip.py    re-create the one clip not included
```

To look at a clip once it is unzipped:

```
pip install numpy opencv-python
python tools/load_example.py EF2_EF1_2 --frame 100 --out vis.png
```

This prints the parameter arrays and saves the frame with the mask, both boxes and the confident keypoints drawn on it.

## Evaluation protocol

- **Input:** the avatar is reconstructed from the first frame (frame 0) of each clip only. No other frame may be used for reconstruction.
- **Test frames:** all remaining frames are held out and evaluated by self-reenactment with the annotated parameters.
- **Head region:** head metrics are computed inside the annotated head box.
- **Facial states:** the frames listed in `metadata/state_frames.csv` (250 each for eye open, eye closed, lip open and lip closed) are evaluated per state inside the head box.

The metrics and the test-time pose alignment are defined in Sections 4 and 6 of the paper. This repository has the image metrics for one image pair: see [Evaluation metrics](README.md#evaluation-metrics).

## Source videos

The clips are taken from three public datasets. Please cite them when you use ExTalkBody.

| Source | Clips | Frames | Video in the zip |
|---|---|---|---|
| Seamless Interaction (Agrawal et al., arXiv:2506.22554) | 14 | 11,721 | Yes |
| AMIS (Bhattacharya et al., ACM MMSys 2025) | 1 | 796 | Yes |
| MultiTalk (Sung-Bin et al., Interspeech 2024) | 1 | 315 | No |

The MultiTalk terms do not allow redistribution of its videos, so that clip comes with annotations only. `tools/fetch_multitalk_clip.py` re-creates the video from its original source. The README in the zip explains how.

## License

The annotations are provided for non-commercial research use under CC BY-NC 4.0. The videos remain under the licenses of their source datasets, and use of the dataset is also subject to those terms:

- Seamless Interaction: CC BY-NC 4.0
- AMIS: see the license of the AMIS dataset
- MultiTalk: non-commercial research use only; redistribution not permitted

The videos show real people. Do not use this data to identify individuals or for any purpose other than research.

## Citation

If you use ExTalkBody, please cite the SRE-Avatar paper: see [Citation](README.md#citation). The zip also has a BibTeX entry, in `CITATION.bib`.

## Contact

For questions, or to request the removal of a clip, contact the corresponding author of the paper.
