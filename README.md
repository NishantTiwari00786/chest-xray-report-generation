# Chest X-Ray Report Generation with Saliency-Guided Attention

A vision-language pipeline that generates radiology reports from chest X-rays using CheXNet (DenseNet-121) for visual feature extraction and GPT-2 for text generation. The core contribution is a lightweight **Saliency Gating Module** (~263K params) that learns which image patches are clinically relevant before the language model sees them — improving BLEU, ROUGE-2, and validation loss over the baseline while producing anatomically meaningful attention heatmaps without any explicit spatial supervision.

**Team:** Nishant Tiwari, Kim Alexander, Lakshmi Vineesha Avarsarala

**My contribution:** Designed and implemented the saliency gating module (sigmoid-bounded patch weighting, entropy regularization, differential learning rates), built the baseline CheXNet + GPT-2 pipeline, extended training to 20 epochs, implemented temperature sampling for inference, and developed the gate attention heatmap visualization.

---

## Key Results

| Metric | Baseline | Gated Model | Change |
|---|---|---|---|
| **BLEU** | 0.0513 | **0.0583** | +13.6% |
| **ROUGE-1** | 0.3704 | 0.3703 | ~same |
| **ROUGE-2** | 0.1299 | **0.1333** | +2.6% |
| **ROUGE-L** | 0.2640 | 0.2610 | −1.1% |
| **Best val loss** | 0.5548 | **0.5105** | −8.0% |

The gated model also trained productively for 20 epochs while the baseline plateaued around 6 — the gate helped the model use visual information more effectively over longer training.

---

## Architecture

```
Chest X-Ray → CheXNet (DenseNet-121) → 49 patch features (1024-dim each)
                                              ↓
                                    Saliency Gating Module
                                    (1024 → 256 → ReLU → 1 → sigmoid)
                                    learns per-patch importance score [0, 1]
                                              ↓
                                    Weighted patch features
                                              ↓
                                         GPT-2 → Generated radiology report
```

**Saliency Gating Module (263K params):** For each of the 49 image patches, the gate produces an importance score between 0 and 1. Patches covering clinically relevant regions (lung fields, cardiac silhouette) get upweighted; less informative patches get suppressed. The gate is trained end-to-end through the report-generation objective with entropy regularization to encourage decisive (near 0 or 1) rather than uniform scores.

**Why this matters:** Standard image-to-text models treat all image patches equally. In chest X-rays, medically important abnormalities often occupy small regions while most of the image is normal tissue. The gate forces the model to spatially prioritize before generating text.

---

## Heatmap Visualizations

The gate learned anatomically meaningful attention without any explicit spatial labels:

- **Normal case:** gate highlighted bilateral lung fields and the cardiac silhouette evenly
- **Cardiomegaly case:** gate focused more strongly on the cardiac region and right lung base

This confirms the gate isn't just learning noise — it's discovering the same regions a radiologist would focus on, purely from the text-generation training signal.

---

## Dataset

| Source | Pairs Used |
|---|---|
| MIMIC-CXR (PhysioNet) | 909 |
| Indiana University (Kaggle) | 3,307 |
| **Total** | **4,216 image-report pairs** |

Split: 80% train / 10% validation / 10% test. A development subset was used to make experimentation feasible; the full MIMIC-CXR (~243K frontal X-rays) is noted as future work.

---

## Qualitative Comparison

The baseline tended to produce generic normal-report-style sentences regardless of actual findings. The gated model produced more detailed language about the cardiomediastinal silhouette, lung inflation, pleural effusion, pneumothorax, and osseous structures — more closely aligned with reference reports.

---

## Project Structure

```
chest-xray-report-generation/
├── chest_xray_report_generation.ipynb   # Full pipeline: data prep → baseline → gated model → evaluation
├── project_report.pdf                    # Full project report with heatmap visualizations
└── README.md
```

## Tech Stack

Python · PyTorch · Hugging Face Transformers · Torchvision · CheXNet (DenseNet-121) · GPT-2 · MIMIC-CXR · Indiana University CXR Dataset

## References

1. Rajpurkar et al. "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning." arXiv:1711.05225, 2017.
2. Cohen et al. "TorchXRayVision: A library of chest X-ray datasets and models." MIDL, 2022.
3. Lin. "ROUGE: A Package for Automatic Evaluation of Summaries." ACL Workshop, 2004.
4. [Indiana University CXR Dataset (Kaggle)](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university)
5. [MIMIC-CXR (PhysioNet)](https://physionet.org/content/mimic-cxr/2.0.0/)

## Acknowledgements

Course project for CS 228 Deep Learning, Winter 2026, UC Riverside.
