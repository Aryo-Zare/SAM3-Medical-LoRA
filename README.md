# SAM3-Medical-LoRA: Parameter-Efficient Adaptation of SAM-3 for Computational Histopathology

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)

**`SAM3-Medical-LoRA`** is a specialized Low-Rank Adaptation (LoRA) training and inference framework for adapting **Segment Anything Model 3 (`SAM-3`)** to dense, tortuous biological structures in computational pathology (specifically Periodic acid–Schiff [PAS] stained renal cortex histology).

This repository serves as the model-adaptation engine for the study:
> ***Parameter-Efficient Adaptation of SAM-3 for Renal Tubule Segmentation: Cross-Species Generalization and Instance-Level Comparison with nnU-Net***  
> **Institution:** Uniklinik RWTH Aachen, Aachen, Germany  
> **Companion Benchmarking & Statistical Evaluation Repository:** [`Aryo-Zare/RT_SAM3+LoRA_vs_nnU-Net`](https://github.com/Aryo-Zare/RT_SAM3+LoRA_vs_nnU-Net)

---

## Key Architectural Extensions for Digital Pathology

This repository is a domain-adapted hard fork of [`Sompote/SAM3_LoRA`](https://github.com/Sompote/SAM3_LoRA), re-engineered for high-resolution ($1024 \times 1024\text{ px}$) histopathology whole-slide image (WSI) crops:

### 1. Custom Composite Histological Loss (`sam3/train/loss/medical_losses.py`)
To address tightly packed cortical tubules, variable epithelial thickness, and peritubular stromal textures, the default segmentation loss was replaced in `sam3/train/loss/loss_fns.py` with a composite objective (`medical_tubule_loss`):

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Focal}} + 0.6 \cdot \mathcal{L}_{\text{Dice}} + 0.4 \cdot \mathcal{L}_{\text{Halo}}$$

* **Focal Loss ($\mathcal{L}_{\text{Focal}}$, $\alpha = 0.25, \gamma = 2.0$):** Penalizes uncertain boundary pixels along the tubular basement membrane.
* **Soft Dice Loss ($\mathcal{L}_{\text{Dice}}$):** Preserves regional foreground coverage and epithelial wall continuity.
* **Iterative Dilation Overlap Regularizer ($\mathcal{L}_{\text{Halo}}$):** Applies 5 iterations of $3 \times 3$ spatial max-pooling (`stride=1, padding=1`) to construct a soft morphological dilation "halo" around predicted and ground-truth masks, penalizing false-positive activations in the immediate peritubular interstitium (active when spatial tensor dimensions exceed $32 \times 32\text{ px}$).

### 2. Pathology-Tuned LoRA Configuration (`configs/META__Tuned-Full-Lora-Config.yaml`)
* **Targeted Submodules:** Injects trainable rank-$8$ LoRA matrices ($\alpha = 16$, dropout $= 0.1$) across the **Vision Encoder**, **Geometry Encoder**, **DETR Encoder/Decoder**, and **Mask Decoder** (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `qkv`, `proj`, `fc1`, `fc2`, `c_fc`, `c_proj`, `linear1`, `linear2`).
* **Frozen Text Encoder (`apply_to_text_encoder: false`):** Prevents overfitting to nominal text tokens on single-class histological targets and embeds target biological semantics directly into the visual/query weights (yielding prompt-invariant tubular extraction at inference).
* **Zero Generic Negatives (`num_negatives: 0`):** Disables synthetic natural-image negative class sampling inappropriate for single-class tissue segmentation.
* **Memory-Optimized Mixed Precision (`bf16`):** Configured for $1024 \times 1024\text{ px}$ crops on a single 24 GB GPU (`batch_size: 1` with `gradient_accumulation_steps: 8` for an effective batch size of 8; AdamW optimizer, $\text{lr} = 2 \times 10^{-5}$, cosine schedule, 50 epochs).

### 3. Reproducible Training Diagnostics (`train_sam3_lora_native.py`)
* Integrated a clean UTF-8 file/console logger (`CleanLogger`) and native **TensorBoard** scalar tracking (`train_loss`, `val_loss`, learning rate, and validation IoU) with automated best-checkpoint serialization (`best_lora_weights.pt`).

---

## Repository Structure

```text
SAM3-Medical-LoRA/
├── configs/
│   ├── META__Tuned-Full-Lora-Config.yaml    # Primary configuration for renal tubule LoRA adaptation
│   └── full_lora_config.yaml                # Base template configuration
├── sam3/
│   ├── model_builder.py                     # Native SAM-3 backbone construction
│   ├── model/                               # Vision Transformer, DETR, and Mask Decoder modules
│   └── train/
│       ├── data/                            # MS COCO dataset loaders and collators
│       └── loss/
│           ├── medical_losses.py            # Custom Focal + Dice + Iterative Dilation Halo loss
│           └── loss_fns.py                  # Loss routing and integration
├── lora_layers.py                           # LoRA injection, weight merging, and serialization utilities
├── train_sam3_lora_native.py                # Main native training loop with TensorBoard & UTF-8 logging
├── validate_sam3_lora.py                    # COCO evaluation (mAP, cgF1, IoU) and NMS post-processing
├── environment.yml                          # Conda environment specification (env_6)
├── requirements.txt                         # Pip package dependencies
└── setup.py                                 # Editable package installer
```

---

## Installation & Setup

```bash
# 1. Clone the repository
git clone https://github.com/Aryo-Zare/SAM3-Medical-LoRA.git
cd SAM3-Medical-LoRA

# 2. Create and activate the Conda environment
conda env create -f environment.yml
conda activate env_6

# 3. Install the repository in editable mode (without overwriting Conda packages)
pip install -e . --no-deps
```

*(Note: Ensure you are authenticated with Hugging Face via `hf auth login` so the base `facebook/sam3` checkpoint can be downloaded automatically on first run).*

---

## Usage

### 1. Dataset Format
The training pipeline expects an MS COCO instance segmentation directory structure with `1024x1024` pixel PNG crops:

```text
coco_dataset/
├── train/
│   ├── _annotations.coco.json
│   └── *.png
├── valid/
│   ├── _annotations.coco.json
│   └── *.png
└── test/
    ├── _annotations.coco.json
    └── *.png
```

Update `data_dir` and `output_dir` in `configs/META__Tuned-Full-Lora-Config.yaml` to point to your local dataset and output directories.

### 2. Training LoRA SAM-3
```bash
python train_sam3_lora_native.py --config configs/META__Tuned-Full-Lora-Config.yaml
```
To monitor training and validation loss curves in real time via TensorBoard:
```bash
tensorboard --logdir <output_dir>/logs
```

### 3. Validation & Inference with Non-Maximum Suppression (NMS)
```bash
python validate_sam3_lora.py \
  --config configs/META__Tuned-Full-Lora-Config.yaml \
  --weights <output_dir>/best_lora_weights.pt \
  --val_data_dir <data_dir>/test
```

For full cross-species benchmarking against **2D nnU-Net** and **Zero-Shot Base SAM-3 (Text-Prompt & AMG)**, diagnostic false-positive error profiling (fragmentation vs. contextual hallucinations), and statistical testing, please see our companion repository:
👉 **[`Aryo-Zare/RT_SAM3-LoRA_vs_nnU-Net__v2`](https://github.com/Aryo-Zare/RT_SAM3-LoRA_vs_nnU-Net__v2)**


---

## Acknowledgments & License

* **Upstream Framework:** This repository builds upon the open-source SAM-3 LoRA implementation by the AI Research Group at King Mongkut's University of Technology Thonburi ([`Sompote/SAM3_LoRA`](https://github.com/Sompote/SAM3_LoRA)) and Meta AI's [`facebookresearch/sam3`](https://github.com/facebookresearch/sam3).
* **License:** Distributed under the **Apache License 2.0**. See `LICENSE` for details.
