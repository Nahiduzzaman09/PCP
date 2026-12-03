
# Weakly Supervised Concept Learning with Class-Level Priors for Interpretable Medical Diagnosis

Official PyTorch implementation of **Prior-guided Concept Predictor (PCP)**.

[![arXiv](https://img.shields.io/badge/arXiv-2511.01131-b31b1b.svg)](https://arxiv.org/abs/2511.01131)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C.svg)](https://pytorch.org/)

**Md Nahiduzzaman, Steven Korevaar, Alireza Bab-Hadiashar, and Ruwan Tennakoon**

RMIT University, Melbourne, Australia

[Paper](https://arxiv.org/abs/2511.01131)

## Overview

Human-interpretable predictions are essential for deploying AI in medical imaging. However, most interpretable-by-design frameworks require sample-level concept annotations, which are costly and impractical to obtain in clinical settings.

We propose a **Prior-guided Concept Predictor (PCP)**, a weakly supervised framework that enables medical concept prediction without explicit concept-level supervision or reliance on vision–language models.

PCP leverages class-level concept priors as weak supervision and incorporates a prior-guided refinement mechanism with KL divergence and entropy regularization to align predictions with clinical knowledge.

The predicted concepts can subsequently be integrated into interpretable-by-design frameworks, including Concept Bottleneck Models (CBMs) and Variational Information Pursuit (V-IP).

## Key Features

- Concept learning without sample-level concept annotations.
- Weak supervision through class-level concept priors.
- Prior-guided attention with residual feature refinement.
- Class-level concept distribution alignment through KL regularization.
- Entropy regularization for selective concept weighting.
- Image-only concept prediction during inference.
- Compatibility with concept-based interpretable classification frameworks.
- Evaluation across multiple medical imaging modalities.

## Methodology

PCP consists of the following components:

1. **Feature Extraction:** An ImageNet-pretrained ResNet backbone extracts visual features from the input image.

2. **Concept Projection:** Visual features are projected into a human-interpretable concept space.

3. **Prior-guided Refinement:** Surrogate concept vectors are generated through Bernoulli sampling from class-level concept priors and used to refine the projected features through residual attention.

4. **Concept Prediction:** Refined features are mapped to concept probabilities through a linear prediction head with sigmoid activation.

5. **Weakly Supervised Optimization:** The model is optimized using a composite objective consisting of triplet loss, class-matching loss, KL divergence, and entropy regularization.

The overall training objective is:

$$
\mathcal{L} =
\mathcal{L}_{trip}
+ \mathcal{L}_{match}
+ \lambda_{KL}\mathcal{L}_{KL}
+ \lambda_{ent}\mathcal{L}_{ent}
$$

During training, class-level priors provide weak supervision. During inference, PCP requires only the input image to predict concept probabilities.

## Repository Structure

```text
.
├── PCP.py               # Prior-guided Concept Predictor
├── losses.py            # Composite training objective
├── train_pcp.py         # Training and evaluation
├── predict.py           # Single-image concept prediction
├── PH2Dataloader.py     # Required PH2 data-loading utilities
└── README.md
```

The current implementation focuses on concept prediction using the PH2 dataset.

## Installation

Create a Python environment:

```bash
conda create -n pcp python=3.10
conda activate pcp
```

Install the required dependencies:

```bash
pip install torch torchvision numpy scikit-learn pillow
```

A CUDA-enabled GPU is recommended for training. CPU execution is also supported.

## Dataset Preparation

The paper evaluates PCP on four medical imaging datasets:

| Dataset | Modality | Images | Classes | Concepts |
|---------|----------|-------:|--------:|---------:|
| PH2 | Dermoscopy | 200 | 2 | 8 |
| WBCatt | Hematology | 10,198 | 5 | 29 |
| HAM10000 | Dermoscopy | 7,818 | 2 | 25 |
| CXR4 | Chest X-ray | 7,135 | 4 | 29 |

The dataset sizes correspond to the experimental subsets used in the paper.

For the current PH2 implementation, prepare:

- Input medical images.
- A JSON file containing training, validation, and test splits.
- A NumPy file containing class-level concept priors.
- A JSON file containing concept-index groups for the grouped KL objective.
- The `PH2Dataloader.py` data-loading module.

Sample-level concept annotations are not used for model optimization or checkpoint selection. They are required by the current evaluation routine to calculate concept prediction accuracy and macro F1-score.

## Class-Level Concept Priors

Class-level concept priors represent the probability of a particular concept appearing in an image belonging to a given diagnostic class:

$$
P(c_m \mid y)
$$

These priors can be obtained from:

- Clinical domain experts.
- Existing medical knowledge.
- Dataset-level statistics.
- Automated knowledge sources.

The prior matrix must have the following shape:

```text
[number_of_classes, number_of_concepts]
```

For PH2, the expected shape is `[2, 8]`.

All prior probabilities must be between 0 and 1. The ordering of classes and concepts must be consistent with the dataset loader.

When estimating priors from annotated data, use only the training partition to avoid validation or test data leakage.

## Training

Train PCP using:

```bash
python train_pcp.py \
    --fold-json data/ph2_folds.json \
    --prior data/ph2_priors.npy \
    --groups data/ph2_groups.json \
    --fold 0 \
    --seed 0 \
    --epochs 200 \
    --batch-size 32 \
    --lr 0.0005 \
    --beta 1.0 \
    --hidden-dim 512 \
    --margin 1.0 \
    --kl-weight 0.3 \
    --entropy-weight 0.01 \
    --output pcp.pt
```

Replace the example data paths with the corresponding files on your system.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Backbone | ResNet-101 |
| Optimizer | Adam |
| Learning rate | 0.0005 |
| Training epochs | 200 |
| Batch size | 32 |
| Hidden dimension | 512 |
| Triplet margin | 1.0 |
| KL regularization weight | 0.3 |
| Entropy regularization weight | 0.01 |
| Refinement strength (beta) | 1.0 |

The configuration above enables both KL and entropy regularization. The training script defaults to an entropy weight of zero unless explicitly specified.

The best model checkpoint is selected using the weakly supervised validation objective, without accessing ground-truth concept annotations.

### KL Regularization

The implementation supports two KL regularization modes:

- **Grouped KL:** Implements Equation (8) from the paper using supplied concept groups.
- **Binary KL:** An alternative formulation used when concept groups are not supplied.

To follow the grouped KL formulation in the paper, provide the `--groups` argument during training.

## Inference

Predict concept probabilities for an individual image:

```bash
python predict.py \
    --checkpoint pcp.pt \
    --image path/to/image.jpg
```

The model returns eight concept probabilities for the PH2 dataset.

No ground-truth concept annotations, diagnostic labels, or class-level priors are required during standard inference.

## Experimental Results

The following results are reported in the paper.

### Concept Prediction Performance

| Method | WBCatt ACC (%) | WBCatt F1 (%) | PH2 ACC (%) | PH2 F1 (%) |
|--------|---------------:|--------------:|------------:|-----------:|
| Fully supervised baseline | 95.29 | 88.77 | 84.38 | 75.38 |
| CLIP | 41.25 | 41.41 | 56.56 | 32.96 |
| SigLIP | 58.05 | 4.58 | 61.25 | 24.79 |
| BioMedCLIP | 55.52 | 12.21 | 61.56 | 43.81 |
| ConceptCLIP | 48.43 | 26.34 | 58.75 | 39.33 |
| **PCP (Ours)** | **90.24** | **79.00** | **74.46** | **69.02** |

PCP substantially improves concept prediction performance over zero-shot vision–language models without requiring sample-level concept supervision.

### Downstream Classification Performance

| Method | WBCatt F1 (%) | PH2 F1 (%) | HAM10000 F1 (%) | CXR4 F1 (%) |
|--------|--------------:|-----------:|----------------:|------------:|
| BlackBox (ResNet) | 98.91 | 95.00 | 85.91 | 88.23 |
| Vanilla-CBM | 96.11 | 77.14 | – | – |
| Vanilla-V-IP | 96.31 | 90.00 | – | – |
| PCP-CBM (Ours) | 95.23 | 45.21 | 77.74 | 82.65 |
| PCP-V-IP (Ours) | 96.22 | 87.50 | 79.85 | 84.32 |

PCP-V-IP achieves competitive classification performance compared with fully supervised interpretable-by-design frameworks while removing the requirement for sample-level concept annotations during training.

The downstream classification results are provided for reference from the paper; the current repository contains the core PH2 concept prediction implementation.

## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{nahiduzzaman2026pcp,
  title   = {Weakly Supervised Concept Learning with
             Class-Level Priors for Interpretable
             Medical Diagnosis},
  author  = {Nahiduzzaman, Md and Korevaar, Steven and
             Bab-Hadiashar, Alireza and Tennakoon, Ruwan},
  journal = {arXiv preprint arXiv:2511.01131},
  year    = {2026}
}
```

## Contact

For questions regarding the paper or implementation, please contact:

**Md Nahiduzzaman**  
School of Computing Technologies  
RMIT University, Melbourne, Australia  
Email: s4045807@student.rmit.edu.au

## Acknowledgements

This work was conducted at RMIT University, Australia.

## Disclaimer

This implementation is intended for research purposes only and is not intended for clinical diagnosis or medical decision-making.
