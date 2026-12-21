# Pretrained shirt segmentation baseline

This stage isolates upper clothing from laundry camera photographs before shirt color and identity classification. It uses the pretrained SegFormer B2 checkpoint [mattmdjaga/segformer_b2_clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes). The model was fine-tuned on the ATR human parsing dataset. Its upper-clothes label is used to generate the shirt mask.

The model card links to the [upstream SegFormer license](https://github.com/NVlabs/SegFormer/blob/master/LICENSE), which limits use to non-commercial research or evaluation. Review the license before any commercial deployment. The repository contains the inference code only, without the model weights or personal photos.

## Setup

Run this on the development PC with the RTX 3090 Ti, rather than on the Raspberry Pi Zero WH.

```powershell
python -m pip install -r ml/requirements.txt
```

For GPU inference, install a CUDA-enabled PyTorch build using the [PyTorch installation selector](https://pytorch.org/get-started/locally/) that matches your system. The script automatically selects CUDA when it is available and otherwise uses CPU.

## Run inference

From the repository root, process the JPEG/PNG/WebP files in your existing local photo folder.

```powershell
python ml/object_segmentation.py --input local_images
```

Or process one image by passing its path.

```powershell
python ml/object_segmentation.py --input local_images/your_photo.jpg --device cuda
```

The first run downloads the model and its configuration from Hugging Face into your local model cache. Image processing takes place on your computer. The default output directory is inside local_images/segmented/, which is ignored by Git.

Each input photo receives a separate output folder containing:

- `mask.png`: white pixels represent the model's upper-clothing prediction.
- `overlay.png`: a green overlay on the original image for visual inspection.
- `shirt.png`: a cropped RGBA image with the background made transparent, for subsequent classification.
- `result.json`: mask coverage, bounding box and detection status.

If the mask is empty or too small, the program records no reliable mask and omits the crop. The default minimum area is 0.5% of the photo and can be adjusted with `--min-area`.

## Test and evaluate

Run the offline unit tests from the repository root after installing Pillow and NumPy.

```powershell
python -m unittest discover -s tests -p "test_object_segmentation.py" -v
```

These tests check label mapping, binary mask resizing, crop colors, transparency, output handling and file selection. They do not verify the learned model's predictions.

Before connecting classification or inventory updates, collect actual camera photographs of all seven shirts under varied lighting, distances and orientations. Inspect the overlays and mark failures. Human parsing models are trained on clothing worn by people, so shirts held up, laid flat or partly occluded may not be segmented accurately. Multiple upper garments can be combined into a single semantic mask. This is a baseline for one garment per image. If the masks are inaccurate, collect annotated masks and fine-tune a clothing segmentation model on the actual setup.
