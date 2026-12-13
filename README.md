# Stable Diffusion LoRA on COCO animal captions

Fine-tuning Stable Diffusion v1.5 for caption-conditioned animal photographs, with an explicit forward diffusion process, a DDIM sampling loop, and paired prompt-adherence evaluation.

The experiment trains rank-8 LoRA adapters in the U-Net while retaining the pretrained text encoder and VAE. Model and evaluator revisions are pinned in the source.

## Contents

- [experiment.ipynb](experiment.ipynb): explanation, stored results, and image-generation example.
- [train_text_to_image.py](train_text_to_image.py): training, sampling, and evaluation.
- [test_text_to_image.py](test_text_to_image.py): existing CPU tests for the split, captions, diffusion, guidance, and prompt scoring.
- [results/](results/): training history, per-prompt scores, metrics, and a comparison gallery.

## Setup and checks

Python 3.11 or 3.12 is recommended.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_text_to_image.py
python train_text_to_image.py --help
```

Full training and generation require a CUDA GPU and downloads of the base model and evaluator. Optional ClearML tracking uses `requirements-tracking.txt`; local execution uses `--assets-dir` and needs no tracking service.

## Reproduce training

Prepare official [COCO 2017 images and captions](https://cocodataset.org/#download) as paired image archives under `assets/`, with a `manifest.json`:

```json
{
  "train": [{"id": 1, "image": "images/train/example.jpg", "captions": ["A dog in a field."]}],
  "val": [{"id": 2, "image": "images/val/example.jpg", "captions": ["A cat on a chair."]}]
}
```

Each image ID must be unique and each row groups all captions for that image. Archive paths must match each row's `image` field. The example shows the schema; supply enough validation images to split it into disjoint validation and test subsets.

```bash
python train_text_to_image.py --assets-dir assets --steps 1000 --batch-size 8 --sample-batch 8 --validate-every 100 --size 512 --sample-size 512 --ddim-steps 30 --lr 5e-5 --rank 8 --dropout 0.1 --guidance 7.5 --seed 42
```

The recorded run used 1,440 training, 64 validation, and 64 test images, with 1,594,368 trainable parameters.

## Recorded results and limits

| Prompt-adherence measure | Base model | Fine-tuned |
|---|---:|---:|
| Swapped-prompt preference, 32 images | 96.875% | 100% |
| Held-out COCO preference, 64 images | 100% | 100% |
| Held-out COCO mean cosine | 0.12515 | 0.12652 |

The adapter makes a small change on this evaluation; these numbers do not establish a general improvement in image quality. The empty-prompt control and paired per-image scores are included in [results/](results/).

![Same-seed prompt comparison](results/prompt_gallery.png)

## Adapter and data

Download [coco-lora-adapter-v1.zip](https://github.com/EgorSavchenko-web/stable-diffusion-coco-lora/releases/download/v1.0/coco-lora-adapter-v1.zip) and extract it into the repository root. The adapter lands at `results/adapter.safetensors`; the notebook's last cell shows how to load it.

COCO photographs and base model weights are not redistributed here. Their original terms apply. This repository contains the coursework implementation, adapter, and experiment evidence.

Course: Practical Machine Learning and Deep Learning, Innopolis University.
