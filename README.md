# ViC-MAE on Tiny-ImageNet-200

Finetuning a self-supervised Vision Transformer and exploring the reliability of its predictions through a local Flask demo. This project was developed for the Semester 5 Artificial Intelligence course at IIIT Vadodara.

![Training and validation curves](output/20260918-044542-vit_base_patch16-224/training_curves.png)

*Training and validation curves from the Kaggle finetuning run.*

## What the project does

We finetuned the released [ViC-MAE](https://github.com/jeffhernandez1995/ViC-MAE) ViT-Base/16 checkpoint on Tiny-ImageNet-200, a dataset of 200 classes with 100,000 training and 10,000 validation images. ViC-MAE pretraining combines masked image reconstruction with contrastive learning from image and video representations. Our work starts from the released pretrained weights.

The web demo accepts an image and displays the top five class predictions. For the matching classifier checkpoint, it also offers:

- Six-view test-time augmentation and temperature-scaled probabilities.
- A low-confidence warning for predictions that may be unreliable.
- A separate outside-classes flag based on the energy of the mean raw logits.
- An optional heatmap showing the original crop, attribution map and overlay.

Both flags are aids for reviewing predictions. Their performance depends on the kinds of images presented to the model.

## Results

| Evaluation | Top-1 | Top-5 | Scope |
| --- | ---: | ---: | --- |
| Final Kaggle training log | 80.77% | 94.39% | Full validation, 33rd completed epoch |
| Local FP16 evaluation of `checkpoint-20.pth` | 77.26% | 93.31% | Full validation |
| Single-view FP32 baseline | 77.24% | 93.34% | Held-out half of validation |
| Six-view reliability pipeline | 78.10% | 93.76% | Held-out half of validation |

The Kaggle run was planned for 40 epochs but stopped after 33 completed epochs because it reached the compute limit. The 33rd-epoch checkpoint was not saved. The measured demo uses `checkpoint-20.pth`. Validation was split by class into 5,000 fit images and 5,000 held-out images for the reliability study. The training run used the validation set for monitoring.

On the held-out half, expected calibration error decreased from 0.1392 to 0.0224 after temperature scaling. The outside-classes flag accepted 95.66% of held-out Tiny-ImageNet images. These measurements describe the available checkpoint and evaluation datasets.

## Run the demo locally

The repository includes the app and reliability settings. You must separately obtain:

1. A finetuned Tiny-ImageNet classifier checkpoint. The pretrained ViC-MAE checkpoint alone cannot supply the trained 200-class head. For the included reliability settings, use the original `checkpoint-20.pth` that matches their recorded SHA-256 hash.
2. The extracted Tiny-ImageNet dataset, arranged with `train/<class-id>/` and `val/<class-id>/` image folders, plus `wnids.txt` and `words.txt` at the dataset root.
3. A checkout of the [original ViC-MAE repository](https://github.com/jeffhernandez1995/ViC-MAE) in the `ViC-MAE/` directory.

The classifier checkpoint and dataset are not included in this repository. The previous local copy was deleted, so the matching weights must be restored from an existing backup or Kaggle output before the measured demo can run. The included settings verify the checkpoint hash before use.

Create a Python environment with PyTorch, torchvision, NumPy, Pillow and Flask, and pin `timm==0.4.12`. The checkpoint loader uses the PyTorch `weights_only` loading API, so use a compatible PyTorch release. The original project environment used Python 3.11.

```powershell
git clone https://github.com/naitikk31/ViC-MAE-TinyImageNet.git
cd ViC-MAE-TinyImageNet
git clone https://github.com/jeffhernandez1995/ViC-MAE.git ViC-MAE
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision numpy pillow flask timm==0.4.12
```

Install the PyTorch build appropriate for your hardware and Python version. Newer `timm` versions can break this repository's Vision Transformer `forward_features` override.

After placing the dataset and matching checkpoint in the paths shown below, start the app:

```powershell
python demo.py --checkpoint "output/20260918-044542-vit_base_patch16-224/checkpoint-20.pth" --data-path "tiny-imagenet-200" --reliability-settings "extension/demo_settings.json" --port 5000
```

Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/). The default server binds to localhost. Images are limited to 8 MiB and 20 megapixels.

`setup_tiny_imagenet.py` contains a hardcoded path from the original machine. Prepare the ImageFolder layout at your chosen location before running the demo, or update that script for your own environment.

## How inference works

```text
Image upload -> resize and normalize -> six image views -> ViT-B/16
  -> average view probabilities -> temperature scaling -> top five + confidence warning
  -> average raw view logits -> energy score -> outside-classes flag
  -> center-crop class attribution -> optional heatmap
```

The demo uses the final normalized CLS-token features and a 200-class linear head. The heatmap uses gradients of the selected class logit over patch tokens. Attribution highlights are relative to an individual image and should be interpreted as coarse evidence.

## Repository contents

```text
demo.py                              Flask application
classifier_checkpoints.py            Checkpoint selection and loading support
demo_ui/                             HTML, CSS and JavaScript
extension/                           Shared inference and attribution code
vicmae_finetune_tinyimagenet.ipynb   Kaggle finetuning notebook
output/20260918-044542-vit_base_patch16-224/
                                     Training log and curves
setup_tiny_imagenet.py               Dataset preparation script
```

The full reliability-study runner, generated reports and local demo screenshots were not present in the recovered GitHub copy. The repository retains the shared inference code and measured settings used by the demo.

## References

- Hernandez, Villegas and Ordonez, *ViC-MAE: Self-Supervised Representation Learning from Images and Video with Contrastive Masked Autoencoders*, ECCV 2024. [Paper](https://arxiv.org/abs/2303.12001)
- He et al., *Masked Autoencoders Are Scalable Vision Learners*, CVPR 2022. [Paper](https://arxiv.org/abs/2111.06377)
- Liu et al., *Energy-based Out-of-distribution Detection*, NeurIPS 2020. [Paper](https://proceedings.neurips.cc/paper_files/paper/2020/hash/f5496252609c43eb8a3d147ab9b9c006-Abstract.html)
