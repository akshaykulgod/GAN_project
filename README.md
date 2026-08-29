# GAN_project

An adversarial malware evasion system using a **Conditional GAN (CGAN)** and a **differentiable surrogate model** to fool a static LightGBM detector trained on the EMBER 2018 dataset. The CGAN learns to generate malware-like feature vectors that the LightGBM classifier misclassifies as benign, demonstrating effective feature-space evasion without touching a single byte of real malware.

---

## 🔍 Project Overview

Modern malware detectors rely on static, feature-based ML classifiers (like LightGBM) trained on large datasets. This project explores a key question in adversarial ML:

> *Can a generative model learn to craft feature vectors that look malicious to a human but appear benign to a trained detector?*

The answer: yes — and this project shows how.

---

## ⚙️ Architecture

### 🧱 Components

| Component | Description |
|---|---|
| **LightGBM Detector** | Static binary classifier trained on EMBER 2018 features. Acts as the adversarial target — never retrained. |
| **Surrogate Model (S)** | A small neural network trained to mimic LightGBM's output. Needed because LightGBM is non-differentiable; gradients flow through S during CGAN training. |
| **Condition Encoder (C)** | Encodes real malicious base vectors into a compact latent condition vector (dim=32). |
| **Generator (G)** | Takes noise + condition → produces adversarial feature vectors that should fool the detector. |
| **Discriminator (D)** | Distinguishes real malicious samples from generated ones. |

### 🔄 Training Pipeline

```
EMBER CSV
    │
    ▼
splitData_scalarVal.py        ← Preprocessing, StandardScaler, train/val split
    │
    ▼
LightGBM.py                   ← Train static detector (saved, never retrained)
    │
    ▼
CGAN.py
    ├── Train Surrogate S on LightGBM predictions
    ├── Train CGAN (G, D, C) with combined loss:
    │       G_loss = Adversarial loss + λ × Evasion loss (via S) + α × Reconstruction loss
    └── Adversarial evaluation loop (5 rounds)
            ├── Generate 1000 samples/round
            ├── Evaluate against real (static) LightGBM
            └── Fine-tune surrogate on disagreement samples
```

---

## 🧠 Model Details

### Conditional GAN

- **Generator**: 3-layer MLP (`latent_dim=64` + `cond_dim=32` → 256 → 256 → `n_features`)
- **Discriminator**: 3-layer MLP with LeakyReLU activations + Sigmoid output
- **Condition Encoder**: 2-layer MLP projecting malicious base vectors to `cond_dim=32`
- **Latent Dimension**: 64
- **Condition Dimension**: 32

### Surrogate Detector

- **Architecture**: 4-layer MLP (n_features → 512 → 256 → 128 → 1) with Dropout + Sigmoid
- **Target**: Trained to replicate LightGBM's `predict_proba` scores
- **Fine-tuning**: Iteratively refined on generated samples where surrogate and LightGBM disagree (threshold: 0.25)

### LightGBM Detector

- **Objective**: Binary classification (malware vs benign)
- **Leaves**: 128 | **Learning Rate**: 0.05 | **Boosting Rounds**: up to 500
- **Early Stopping**: 30 rounds patience
- **Input**: StandardScaled EMBER feature vectors (mean 0, unit variance)

> ⚠️ **Scaling consistency matters.** The detector, surrogate, and generator all
> operate in the **same StandardScaled space**. An earlier version applied a second
> MinMax scaler on top inside `CGAN.py`, which fed the detector a distribution it was
> never trained on and produced misleading metrics. See
> [`SCALING_FINDINGS.md`](SCALING_FINDINGS.md) and `diagnose_scaling.py` for the full
> analysis.

---

## 📂 Repository Structure

```
GAN_project/
│
├── splitData_scalarVal.py       # Data preprocessing and train/val splitting (StandardScaler)
├── LightGBM.py                  # LightGBM detector training
├── CGAN.py                      # CGAN + surrogate training + adversarial eval loop
├── diagnose_scaling.py          # Diagnostic: true val AUC + true evasion (retrains nothing)
│
├── SCALING_FINDINGS.md          # Analysis of the double-scaling bug and its fix
├── README.md
├── .gitignore
│
└── Screenshots/
    └── LightGBM_training.png    # Training loss/metric curves for LightGBM
```

---

## 📊 Results

The CGAN was evaluated over **5 adversarial rounds**, generating 1000 samples per round and measuring the fraction that the real (static) LightGBM classified as benign. All numbers below are under **correct, consistent StandardScaling** (see the scaling note above).

| Metric | Value |
|---|---|
| Validation AUC (LightGBM, unchanged) | **0.9988** |
| Surrogate–LightGBM Agreement | **100%** |
| Evasion Rate (% scored benign by LightGBM) | **100%** (median detector prob ≈ 0.007) |

> The LightGBM detector was **never retrained** during adversarial evaluation — evasion is purely the result of the CGAN optimizing against the detector's decision surface (via the differentiable surrogate).

**Honest framing of the evasion result:** these are **generated malware-conditioned feature vectors**, not confirmed malicious samples. The attack operates purely in feature space with a very small reconstruction penalty, so a high evasion rate reflects that the generator found a region the detector scores as benign — it does **not** prove maliciousness is preserved. The strong baseline detector (val AUC 0.9988) is a genuine, correctly-measured result; the earlier "AUC dropped 0.97 → 0.67" claim was a double-scaling artifact, not an attack effect.

---

## 🗃️ Dataset

**EMBER 2018** — Elastic Malware Benchmark for Empowering Researchers

- ~1M PE file feature vectors (malware + benign)
- 2381-dimensional feature space (PE header, imports, section info, byte histograms, etc.)
- [EMBER GitHub](https://github.com/elastic/ember)

> Download the dataset separately. Place the CSV at the path configured in `LightGBM.py`.

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch lightgbm scikit-learn shap numpy pandas joblib matplotlib
```

### Step 1 — Preprocess Data

```bash
python splitData_scalarVal.py
```

Scales features using StandardScaler and saves the scaler to `artifacts_full/`.

### Step 2 — Train the LightGBM Detector

```bash
python LightGBM.py
```

Trains and saves the static LightGBM model to `artifacts_full/lgb_model_round0.joblib`.

### Step 3 — Train CGAN + Run Adversarial Evaluation

```bash
python CGAN.py
```

This script:
1. Trains a differentiable surrogate to mimic LightGBM
2. Trains the CGAN (G, D, C) using adversarial + evasion loss
3. Runs 5 adversarial generation rounds against the static LightGBM
4. Logs evasion rate, surrogate agreement, and SHAP feature shifts per round

---

## 🔬 Key Design Choices

**Why a surrogate model?** LightGBM is a tree-based model — gradients can't flow through it. The surrogate neural network acts as a differentiable proxy during CGAN training, letting the generator's evasion loss actually backpropagate.

**Why conditional generation?** Conditioning on real malicious base vectors ensures the generator produces samples that remain in the malware feature distribution rather than drifting to arbitrary benign-looking noise.

**Why label smoothing in the discriminator?** Real labels are smoothed to 0.81 and fake labels to 0.2 to stabilize GAN training and prevent the discriminator from becoming overconfident.

---

## 📈 Artifacts Saved

After training, `artifacts_full/` contains:

```
g_cgan.pth               ← Generator weights
d_cgan.pth               ← Discriminator weights
c_enc.pth                ← Condition encoder weights
surrogate_detector.pth   ← Surrogate model weights
lgb_model_round0.joblib  ← Static LightGBM detector
metrics_log.json         ← Per-round evasion % and AUC
shap_log.json            ← Per-round SHAP feature shift analysis
X_train.npy / y_train.npy
X_val.npy   / y_val.npy
scaler.joblib
```

---

## 🛡️ Disclaimer

This project is intended strictly for **academic and research purposes** in the field of adversarial machine learning and cybersecurity. It operates entirely in **feature space** — no real malware binaries are created, modified, or executed at any point.

---

## 🧰 Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-green)
![SHAP](https://img.shields.io/badge/SHAP-explainability-purple)
![Dataset](https://img.shields.io/badge/Dataset-EMBER%202018-red)
