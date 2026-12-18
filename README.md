# Localization of Epileptic Seizures

### Supervised and Unsupervised Deep Learning for Seizure Onset Zone Detection on Stereo-EEG

**Md Mostafijur Rahman** · Supervisor: **Dr. Subhajit Chakrabarty**
Louisiana State University Shreveport (LSUS) · CST 799 Thesis

![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-ee4c2c) ![MNE](https://img.shields.io/badge/MNE--Python-sEEG-informational) ![braindecode](https://img.shields.io/badge/braindecode-DIVER--1-purple)

---

## Overview

Surgery can stop seizures in drug-resistant focal epilepsy, but only if the **seizure onset zone (SOZ)** is found. Clinicians find it by reading stereo-EEG (sEEG) recordings from 100–250 depth contacts per patient by eye, which is slow and subjective.

This repository compares two deep learning approaches that rank every **channel, electrode and brain zone** of a recorded seizure by how likely it is to be the SOZ:

1. **Supervised:** the pretrained EEG/iEEG foundation model **DIVER-1** (`braindecode/DIVER-1-1s-small`) with a per-channel MLP head, trained with patient-wise cross-validation.
2. **Unsupervised (main method):** a **patient-specific deep convolutional denoising autoencoder**, trained only on each patient's own pre-ictal baseline. **No SOZ labels are used in training.** Channels are scored by how *early* and how *strongly* their reconstruction error departs from baseline at seizure onset.

The unsupervised pipeline is validated on an institutional dataset (LSU Health Shreveport). It is then applied **unchanged** to an independent public dataset with surgical outcomes (HUP, OpenNeuro ds004100).

```mermaid
flowchart TD
    A[sEEG EDF recordings<br/>LSUH: 17 patients · HUP ds004100: 36 patients] --> B[Preprocessing<br/>onset t0 · notch 60/120/180 Hz · band-pass · 500 Hz]
    B --> C[Supervised - LSUH<br/>frozen DIVER-1 encoder<br/>2-s ictal segments → channel tokens<br/>per-channel MLP head · 5-fold patient CV]
    B --> D[Unsupervised - LSUH + HUP<br/>bipolar montage<br/>per-patient denoising AE on pre-ictal baseline<br/>reconstruction-error z-score]
    C --> E[SOZ probability per channel]
    D --> F[Early-weighted score<br/>→ electrode → brain zone<br/>→ candidate SOZ tiers]
    E --> G[Evaluation only<br/>AUROC · F1 · precision@k · silhouette<br/>HUP: SOZ · resected contacts · Engel outcome]
    F --> G
```

---

## Key results

### LSU Health Shreveport (17 patients, 86 seizures)

| Model | Level | AUROC | F1 | Silhouette |
|---|---|---|---|---|
| **DIVER-1 + MLP** (supervised, held-out patients) | channel | **0.72** mean per patient (pooled 0.67) | macro-F1 **0.56** (95% CI 0.48–0.64) | 0.52 (k-means on embeddings) |
| **Autoencoder** (unsupervised) | electrode | **0.69** (95% CI 0.57–0.81), p = 0.007 vs chance | macro-F1 0.57 | **0.45** (95% CI 0.29–0.57) |
| **Autoencoder** (unsupervised) | brain zone | 0.73 | macro-F1 **0.60** (0.52 with LOPO-CV threshold) | 0.38 |
| Line length (classical baseline) | electrode | 0.62 | – | – |
| Spectral descriptor (classical baseline) | electrode | 0.61 | – | – |
| Autoencoder, no early weighting (ablation) | electrode | 0.65 | – | – |

- The autoencoder's **top-ranked zone was clinician-marked in 12 of 17 patients**.
- Weighting the **onset** over later **spread** improves the result (0.69 vs 0.65).
- The silhouette scores use the **model's own SOZ/non-SOZ split** (no labels). They measure how clearly the candidates stand apart, not whether they are correct.

### HUP, OpenNeuro ds004100 (36 patients, external validation, pipeline unchanged)

| Metric (autoencoder) | All (36) | Not seizure-free (15) | Seizure-free, Engel I (20) |
|---|---|---|---|
| Contact AUROC vs. SOZ | **0.75** | 0.72 | **0.79** |
| Electrode AUROC vs. SOZ | 0.78 | 0.74 | 0.81 |
| Contact AUROC vs. resected contacts | 0.75 | 0.76 | 0.77 |
| Electrode macro-F1 | 0.66 | 0.61 | 0.69 |
| Top electrode is SOZ | 19/36 | 6/15 | 13/20 |

Agreement was higher in seizure-free patients, but the difference was not significant (one-sided Mann-Whitney p = 0.125).

---

## Datasets

| | **LSUH** (Dataset 1) | **HUP – OpenNeuro ds004100** (Dataset 2) |
|---|---|---|
| Source | LSU Health Shreveport, institutional | Hospital of the University of Pennsylvania, public |
| Patients used | 17 (18 implants; P16 and P16.1 are one patient) | 36 sEEG subjects with ictal runs |
| Seizures | 86 clips with a detected onset (of 131 montage-matched EDFs) | up to 3 per subject |
| Contacts | 2,792 sEEG contacts, 227 electrodes | contact-level |
| SOZ labels | clinician focus notes, electrode/region level (≈35% of channels) | contact-level `status_description` (7.7% of sEEG channels) |
| Surgical outcome | not available | Engel class |
| Format | EDF per post-operative day (`P02/POD1/*.edf`) | BIDS iEEG (EDF + `channels.tsv` + `events.tsv`) |
| Used for | both models | unsupervised model, external validation |

> **Data availability.** The LSUH recordings are institutional patient data and are **not included** in this repository. HUP can be downloaded from [OpenNeuro ds004100](https://openneuro.org/datasets/ds004100).

The LSUH clinician notes were standardized into `LSUH_SOZ_ground_truth_standardized.xlsx`. Its `SOZ_channels` sheet has one row per EDF channel, in the ds004100 `channels.tsv` convention, with the columns `soz`, `soz_primary`, `region_code`, `std_electrode` and `use_for_seeg_model`. Its `Ictal_annotations` sheet holds onset and offset times where these are known.

---

## Notebooks

| Notebook | Type | What it does |
|---|---|---|
| [`10_unsupervised_Loc_SOZ.ipynb`](10_unsupervised_Loc_SOZ.ipynb) | ⭐ **Main method – unsupervised** | Patient-specific denoising autoencoder with seizure-wise cross-validation; early-weighted scoring; electrode and zone ranking with candidate tiers (primary / consistent / intermittent); LOPO-CV threshold; LL and spectral baselines; anatomy prior; validation on LSUH; external validation on HUP; Excel workbook and zone maps. No labels are read before the validation section. |
| [`CST799_DIVER1_SOZ_LSUH.ipynb`](CST799_DIVER1_SOZ_LSUH.ipynb) | Supervised | DIVER-1 encoder + per-channel MLP head on 2-s ictal segments; GroupKFold by patient; per-patient AUROC, AUPRC and precision@k. |
| [`11_F1_Silhouette_SOZ.ipynb`](11_F1_Silhouette_SOZ.ipynb) | Add-on metrics | F1 / macro-F1 for both models and silhouette scores for the autoencoder, computed from saved results. No retraining. |
| [`CST799_DIVER1_Clustering_Indices.ipynb`](CST799_DIVER1_Clustering_Indices.ipynb) | Add-on | Clusters the frozen DIVER-1 channel embeddings without labels: silhouette, WCSS/elbow, Davies-Bouldin, Calinski-Harabasz, Ward. |
| [`CST799_DIVER1_predict_single_EDF.ipynb`](CST799_DIVER1_predict_single_EDF.ipynb) | Tool | Scores one EDF file: a zero-shot fold head plus an unsupervised embedding-shift score. |
| [`CST799_Unsupervised_SOZ_LSUH.ipynb`](CST799_Unsupervised_SOZ_LSUH.ipynb) | Earlier version | First unsupervised framework (LL / HFER / AE / DIVER deviation). Superseded by notebook 10 and kept for reference. |

Run order: `CST799_DIVER1_SOZ_LSUH` → `10_unsupervised_Loc_SOZ` → `11_F1_Silhouette_SOZ`. The two clustering and single-EDF add-ons are optional.

---

## Repository structure

```text
seeg-ez/
├── README.md
├── 10_unsupervised_Loc_SOZ.ipynb
├── CST799_DIVER1_SOZ_LSUH.ipynb
├── CST799_DIVER1_Clustering_Indices.ipynb
├── CST799_DIVER1_predict_single_EDF.ipynb
├── CST799_Unsupervised_SOZ_LSUH.ipynb
├── 11_F1_Silhouette_SOZ.ipynb
├── paper/
│   └── Localization_of_Epileptic_Seizures_IEEE.docx
└── outputs/                     # created when the notebooks run (not tracked)
    ├── 8. DIVER-1 SOZ/          # predictions, fold heads, metrics, figures
    ├── 10_unsupervised_Loc_SOZ/ # LSUH_unsupervised_SOZ_zone_analysis.xlsx, HUP_validation.xlsx, zone maps
    └── 11_F1_Silhouette/        # F1_Silhouette_summary.xlsx
```

---

## How to run

**1. Install** (Python ≥ 3.11; a GPU is optional)

```bash
pip install "braindecode[hub]>=2.0" mne torch scikit-learn scipy pandas openpyxl matplotlib jupyter
```

**2. Set the paths** in Section 0 of each notebook, or set them as environment variables:

| Variable | Meaning | Example |
|---|---|---|
| `SEEG_EZ_PROJECT` | project folder | `D:\CSC667\seeg-ez` |
| `LSUH_DATA_ROOT` | LSUH EDF root (`P*/POD*/*.edf`) | `D:\CST799\SEEG-LSUH` |
| `HUP_ROOT` | ds004100 BIDS root | `D:\OpenNuro\ds004100` |
| `LSUH_GT_XLSX` | standardized label workbook | `outputs\8. DIVER-1 SOZ\LSUH_SOZ_ground_truth_standardized.xlsx` |

**3. Run** each notebook with **Run All**. The first DIVER-1 run downloads the weights from Hugging Face.

**4. Read the results:**
- `outputs/10_unsupervised_Loc_SOZ/LSUH_unsupervised_SOZ_zone_analysis.xlsx` has one sheet per view: `Patient_summary`, `Zone_analysis`, `Electrode_mapping`, `Zone_CV`, `Seizure_votes` and `Bipolar_pairs`.
- `outputs/10_unsupervised_Loc_SOZ/HUP_validation.xlsx` has the external validation by subject and by outcome.
- `outputs/11_F1_Silhouette/F1_Silhouette_summary.xlsx` has the F1 and silhouette summary.

> Do **not** tune the scoring constants (`Z_THR`, `SUSTAIN`, `TAU`, `SOZ_THR`, `TOPK`) on the LSUH labels. They were fixed before any label was read.

---

## Method details

| Step | Setting |
|---|---|
| Onset `t0` | clinician annotation if available, otherwise automatic line-length detector (90th-percentile ratio ≥ 2 for 5 s) |
| Filtering | notch 60/120/180 Hz, band-pass, resample to 500 Hz |
| Supervised input | monopolar, 2-s non-overlapping ictal windows (2,711 windows), recording-robust scaling, channel type `seeg` |
| Supervised head | LayerNorm → Linear(256) → GELU → Dropout(0.3) → Linear(1); BCE with `pos_weight`; AdamW; early stopping |
| Unsupervised input | bipolar pairs; window = [baseline ≤ 40 s][20 s before `t0`][20 s after `t0`] |
| Autoencoder | 1-D conv encoder (4 layers, 500 samples → 8×16) + transposed-conv decoder (4 layers); Gaussian noise + 0.2-s masking; trained per patient on baseline only; seizure-wise 3-fold CV |
| Channel score | robust z of reconstruction error vs. own baseline; involvement = z > 3 for 3 s; early weight `exp(−(t − t_first)/5 s)`; patient-relative z; median over seizures |
| Aggregation | electrode = mean of its top-3 channels; zone (hemisphere + region) = best electrode |
| Candidate tiers | primary (top-ranked), consistent (score ≥ 3), intermittent (≥ 3 in ≥ 25% and ≥ 2 seizures) |
| Metrics | AUROC, F1 / macro-F1, precision@k, silhouette; 5,000-sample bootstrap CI; Wilcoxon; within-patient permutation test |

---

## Limitations

- LSUH markings are **region-level clinical hypotheses without surgical outcome**, so the LSUH numbers measure agreement with the clinicians, not correctness. An anatomy-only prior that never looks at EEG scored an electrode AUROC of 0.75.
- All LSUH onsets came from the automatic detector; 45 of 131 clips had no detected onset.
- 17 patients give wide confidence intervals. The supervised (channel, monopolar) and unsupervised (electrode, bipolar) results are not on identical units.
- LSUH has no electrode coordinates, so zones come from electrode names and the DIVER-1 position slot is empty.

**Future work:** clinician onset times; fine-tuning the last DIVER-1 blocks; co-registered CT/MRI coordinates; graph neural networks over electrode connectivity; tuning on HUP only and re-running LSUH once as an untouched test set.

---

## Key references

- D. D. Han *et al.*, "DIVER-1: Deep integration of vast electrophysiological recordings at scale," arXiv:2512.19097, 2025.
- J. M. Bernabei *et al.*, "Quantitative approaches to guide epilepsy surgery from intracranial EEG," *Brain*, 146(6), 2248–2258, 2023. (HUP dataset)
- F. Bartolomei, P. Chauvel, F. Wendling, "Epileptogenicity of brain structures in human temporal lobe epilepsy," *Brain*, 131(7), 1818–1830, 2008.
- P. Vincent *et al.*, "Extracting and composing robust features with denoising autoencoders," *ICML*, 2008.
- P. J. Rousseeuw, "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis," *J. Comput. Appl. Math.*, 20, 53–65, 1987.
- A. Gramfort *et al.*, "MEG and EEG data analysis with MNE-Python," *Front. Neurosci.*, 7, 267, 2013.

---

## Citation

```bibtex
@misc{rahman2026soz,
  author       = {Rahman, Md Mostafijur and Chakrabarty, Subhajit},
  title        = {Localization of Epileptic Seizures: Supervised and Unsupervised Deep Learning
                  for Seizure Onset Zone Detection on Stereo-EEG},
  year         = {2026},
  institution  = {Louisiana State University Shreveport},
  howpublished = {\url{https://github.com/<username>/<repository>}}
}
```

## Acknowledgments

We thank the epilepsy team at LSU Health Shreveport for the sEEG recordings and seizure-focus annotations, and the authors of the HUP dataset and of DIVER-1 for making their data and model public. This work was presented as a poster at the LBRN Annual Meeting, January 23, 2027.

## License

<!-- choose a license, e.g. MIT, and add a LICENSE file -->
Code: to be added. Patient data are not distributed.
