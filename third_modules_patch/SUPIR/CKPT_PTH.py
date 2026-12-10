# Paths are relative to this module: the PERSONA drivers chdir into third_modules/SUPIR before
# calling test.py. LLAVA_* are only read when test.py runs without --no_llava.
LLAVA_CLIP_PATH = './pretrained_weights/LLaVA1.5/clip-vit-large-patch14-336'
LLAVA_MODEL_PATH = './pretrained_weights/LLaVA1.5/llava-v1.5-13b'
SDXL_CLIP1_PATH = './pretrained_weights/clip-vit-large-patch14'
SDXL_CLIP2_CKPT_PTH = './pretrained_weights/CLIP-ViT-bigG-14-laion2B-39B-b160k/open_clip_pytorch_model.bin'