# DarkFlow-X: Optical Flow Under Extreme Illumination Adversity

DarkFlow-X is an observability-guided optical flow refinement and uncertainty estimation framework designed to handle severe illumination corruptions, including **extreme darkness**, **optical glare**, and **sensor saturation clipping**, as well as their **simultaneous combination**.

Standard deep optical flow models (e.g., SEA-RAFT, RAFT) assume brightness constancy and clear visual gradients. Under severe adverse illumination, these models fail in two distinct ways:
1. **Additive Deception (Glare):** Optical flare patterns and caustic rings create moving artifacts that distract correlation volumes, causing networks to track the flare rather than the underlying scene geometry.
2. **Degenerate Voids (Darkness & Saturation):** In pitch darkness (photon noise floor) or clipped white blowout, spatial gradients flatline ($\nabla I \approx 0$). Models produce unconstrained guesses with high, uncalibrated confidence.

DarkFlow-X solves this by decoupling the problem into **evidence discovery** and **boundary-conditioned inpainting**:
* **ObservabilityNet** predicts an explicit pixel-level observability map $M_{\text{obs}}(x, y) \in [0, 1]$ from structural gradients and temporal variance.
* **FlowRefinementNet** uses a thresholded gate $\text{gate} = \text{ReLU}((0.5 - M_{\text{obs}})/0.5)^p$ to strictly protect clean pixels ($M \ge 0.5$) from degradation, while using dilated residual convolutions (receptive field $> 125\text{ px}$) to diffuse valid motion from surrounding observable boundaries into corrupted patches.
* **Uncertainty Calibration:** It turns a deterministic black box into an epistemic-aware system, producing up to **$2.76\times$ higher uncertainty** in corrupted regions for safety-critical downstream navigation and SLAM.

---

## 1. Repository Structure & File Guide

```text
DarkFlowX/
│
├── darkflow/
│   ├── configs/                        # YAML experiment configurations
│   │   ├── darkflow.yaml               # Darkness corruption configuration
│   │   ├── glare.yaml                  # Glare corruption configuration
│   │   ├── saturation.yaml             # Saturation clipping configuration
│   │   └── combined.yaml               # Combined multi-corruption grand challenge
│   │
│   ├── datasets/
│   │   └── darkness_dataset.py         # Low-level dataset parser for corrupted pairs & .flo files
│   │
│   ├── features/
│   │   ├── gradient.py                 # Sobel grayscale spatial gradient magnitude extraction
│   │   └── localised_norm.py           # Local temporal difference norm across spatial windows
│   │
│   ├── models/
│   │   ├── observability_net.py        # Dilated residual CNN predicting observability map M_obs
│   │   └── flow_refinement_net.py      # Dilated residual flow inpainting network with threshold gate
│   │
│   ├── pipeline/                       # Offline precomputation scripts (disk-cached for speed)
│   │   ├── generate_searaft.py         # Runs frozen baseline SEA-RAFT on image pairs -> saves .npy
│   │   ├── generate_features.py        # Computes gradient & localized norm feature maps -> saves .npy
│   │   └── prepare_targets.py          # Generates ground-truth observability targets M_obs_gt -> saves .npy
│   │
│   ├── training/
│   │   ├── dataset.py                  # High-throughput PyTorch Dataset loading precomputed .npy tensors
│   │   ├── losses.py                   # Joint loss, dual-anchor flow loss, L2 delta regularization
│   │   ├── train.py                    # 50-epoch training loop with cosine LR annealing & best checkpointing
│   │   └── validate_data.py            # Sanity checker verifying cached tensor shapes and finite values
│   │
│   ├── evaluation/
│   │   ├── metrics.py                  # Decoupled metrics: EPE, KITTI Fl-all, Regional EPE, AUSE, Bootstrap CI
│   │   ├── evaluate.py                 # Full evaluation engine for model vs baseline across splits & severities
│   │   └── aggregate_results.py        # Aggregator compiling master reports, CSV summaries & backup archives
│   │
│   └── utils/
│       └── flow_io.py                  # Middlebury/Sintel .flo read and write utilities
│
├── tests/
│   ├── test_models.py                  # Unit tests for ObservabilityNet and FlowRefinementNet
│   └── test_evaluation_metrics.py      # Numerical verification of all metric functions
│
├── checkpoints/                        # Pretrained model weights (e.g. SEA-RAFT model.safetensors)
├── experiments_archive/                # Permanent archive of models and logs across benchmark tracks
├── results/                            # Generated evaluation JSONs and consolidated reports
├── requirements.txt                    # Python package dependencies
└── README.md                           # Project documentation
```

### Module Breakdown

| Directory / File | Core Responsibility |
|:---|:---|
| `darkflow/configs/*.yaml` | Central configuration defining dataset paths, scene splits (15 train, 3 val, 5 test), severities (S1–S4), loss weights ($\lambda_{\text{obs}}, \lambda_{\text{flow}}, \lambda_{\text{reg}}$), and training hyperparameters. |
| `darkflow/models/observability_net.py` | 4-block dilated residual network ($d \in [1, 2, 4, 8]$) predicting continuous observability $M_{\text{obs}} \in [0, 1]$. Receptive field is $\approx 45\text{ px}$. |
| `darkflow/models/flow_refinement_net.py` | 5-block dilated residual network ($d \in [1, 2, 4, 8, 16]$) with zero-initialized residual head and threshold gate. Receptive field exceeds $125\text{ px}$, allowing long-range boundary diffusion. |
| `darkflow/training/losses.py` | Implements the **Dual-Anchor Flow Loss**: $\mathcal{L}_{\text{flow}} = \mathcal{L}_{\text{global}} + \alpha_{\text{focus}} \cdot \mathcal{L}_{\text{focus}}$, preventing the 90% observable pixels from diluting gradients in corrupted regions, plus L2 regularization on $\Delta F$. |
| `darkflow/pipeline/*.py` | Offline extraction pipeline. Precomputing SEA-RAFT flows, feature maps, and ground-truth targets avoids redundant forward passes during training, reducing per-epoch time to $\approx 2.5\text{--}5\text{ minutes}$. |
| `darkflow/evaluation/metrics.py` | Pure NumPy/PyTorch evaluation module implementing mean EPE, outlier thresholds (PX-1, PX-3, PX-5), KITTI Fl-all, regional low-obs error gap ($\rho_{\text{gap}}$), AUSE sparsification curves, uncertainty contrast ($\rho_\sigma$), and paired bootstrap confidence intervals. |
| `darkflow/evaluation/evaluate.py` | CLI benchmarking engine. Evaluates single models or runs side-by-side comparisons against baseline SEA-RAFT across splits and severities, outputting structured JSON logs and formatted Markdown tables. |
| `darkflow/evaluation/aggregate_results.py` | Gathers all evaluation JSONs across runs, isolates authoritative golden benchmarks, produces consolidated CSV/Markdown reports, and packages compressed backup archives. |

---

## 2. End-to-End Pipeline Workflow

The complete DarkFlow-X lifecycle moves through four stages:

```
[Corrupted Image Pairs] ───► 1. Preprocessing Pipeline ───► [Cached Tensors (.npy)]
                                 • generate_searaft.py           • Baseline flow (F_sea)
                                 • generate_features.py          • Sobel gradient & local norm
                                 • prepare_targets.py            • Ground-truth M_obs target
                                                                          │
                                                                          ▼
[Evaluated Checkpoints] ◄─── 3. Evaluation Engine  ◄─── 2. Training Loop (train.py)
  • evaluate.py                  • EPE, Fl-all, Outliers          • Joint Multi-Task Loss
  • metrics.py                   • Low-Obs Regional Gain          • Cosine LR Annealing (1e-4 -> 1e-6)
  • aggregate_results.py         • Bootstrap CI (p-value)         • Zero-leakage Threshold Gating
                                 • Uncertainty Contrast (ρ_σ)     • Best-model tracking
```

---

## 3. Authoritative Benchmark Results

All models were evaluated on the **MPI Sintel** adverse benchmark across 4 severities ($S_1\text{ to }S_4$) on both the **Validation split** (3 scenes: `alley_2`, `ambush_4`, `bamboo_1`) and the **Held-Out Test split** (5 completely unseen scenes: `cave_2`, `market_2`, `mountain_1`, `shaman_2`, `sleeping_1`).

### Master Multi-Corruption Matrix

| Corruption Track | Split & Condition | Samples | Baseline SEA-RAFT | DarkFlow-X | Delta ($\Delta$) | % Improvement | Low-Obs Region Δ | KITTI Fl-all Δ | Uncertainty Contrast ($\rho_\sigma$) | Scene Win Rate |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Combined** | **Held-Out Test (5 Unseen Scenes)** | 980 | 6.433 px | **6.319 px** | **-0.115 px** | **+1.78%** | **-0.158 px** | **-0.757%** | **1.41×** | **5/5 (100%)** |
| **Combined** | **Validation Split (3 Scenes)** | 520 | 6.794 px | **6.671 px** | **-0.123 px** | **+1.81%** | **-0.225 px** | **-0.786%** | **1.45×** | **3/3 (100%)** |
| **Glare** | **Held-Out Test (5 Unseen Scenes)** | 980 | 4.232 px | **4.189 px** | **-0.043 px** | **+1.01%** | **-0.123 px** | **-0.347%** | **2.14×** | **5/5 (100%)** |
| **Glare** | **Validation Split (3 Scenes)** | 520 | 5.246 px | **5.202 px** | **-0.043 px** | **+0.83%** | **-0.126 px** | **-0.401%** | **2.06×** | **3/3 (100%)** |
| **Saturation** | **Validation Split (S1–S4 Full)** | 520 | 3.514 px | **3.501 px** | **-0.013 px** | **+0.37%** | **-0.059 px** | +0.188% | **2.76× (Peak)** | Low-Obs Win |
| **Saturation** | **Test Split (S1–S4 Full)** | 980 | 1.303 px | **1.315 px** | +0.012 px | Parity | +0.005 px | +0.206% | **2.62×** | Sub-pixel Parity |
| **Saturation** | **S1–S3 In-Dist Test (Quadratic Gate)** | 735 | 1.252 px | **1.262 px** | +0.010 px | Parity | **-0.005 px** | +0.149% | **2.61×** | Low-Obs Win |
| **Darkness** | **Validation Split (Best Parity)** | 520 | 5.712 px | **5.744 px** | +0.032 px | Parity | +0.026 px | +0.881% | **1.60×** | Parity (`bamboo_1` $+3.9\%$) |

---

## 4. Key Scientific Findings

### 1. Additive Deception vs. Degenerate Voids
* **Glare (Active Flow Inpainting):** Moving optical flares introduce deceptive false-correlation peaks into baseline cost volumes. DarkFlow-X suppresses the flare footprint ($M < 0.5$) and inpaints boundary flow, beating SEA-RAFT across **100% of unseen test scenes** ($p = 0.0000$).
* **Darkness & Saturation (Uncertainty Calibration):** When an entire region flatlines into pure white clipping ($RGB = 1.0$) or sensor noise floor ($RGB \approx 0.0$), visual gradients vanish ($\nabla I = 0$). Here, local motion recovery is theoretically unobservable. DarkFlow-X achieves **sub-pixel baseline parity** while delivering safety-critical **epistemic uncertainty** ($\rho_\sigma = 2.61\text{--}2.76\times$ higher in corrupted pixels).

### 2. Multi-Adversity Generalization on Combined Corruptions
When corruptions occur simultaneously, DarkFlow-X achieves its strongest gains:
* **$-0.115\text{ px}$ global reduction** on held-out test frames ($p = 0.0000$, CI: $[-0.135, -0.095]$).
* **100% Win Rate across all 8 evaluated scenes** (both Val and Test).
* **Catastrophic Outlier Reduction:** In severe $S_4$ conditions, KITTI Fl-all outliers dropped by **$5.0\%$ absolute** ($52.5\% \to 47.5\%$).

---

## 5. Getting Started & Reproducing Experiments

### Installation

```bash
# 1. Clone repository
git clone -b Full-Pipeline https://github.com/shlok-mehndiratta/DarkFlowX.git
cd DarkFlowX

# 2. Set up virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Pretrained Baseline Setup
Download the SEA-RAFT Spring checkpoint and place it under:
```text
checkpoints/sea_raft_spring_M/model.safetensors
```

### Data Layout
Corrupted image pairs should be organized by regime and severity:
```text
data/corrupted_pairs/
├── darkness/     [S1, S2, S3, S4]
├── glare/        [S1, S2, S3, S4]
├── saturation/   [S1, S2, S3, S4]
└── combined/     [S1, S2, S3, S4]
```

---

## 6. Running the Pipeline

### Step 1: Precompute Offline Tensors
Run precomputation for your target regime (e.g. `combined.yaml`, `glare.yaml`, `saturation.yaml`, or `darkflow.yaml`):

```bash
# 1. Extract baseline SEA-RAFT flows
python -m darkflow.pipeline.generate_searaft --config darkflow/configs/combined.yaml --split all

# 2. Extract Sobel gradient and localized norm features
python -m darkflow.pipeline.generate_features --config darkflow/configs/combined.yaml --split all

# 3. Generate ground-truth observability targets
python -m darkflow.pipeline.prepare_targets --config darkflow/configs/combined.yaml --split all
```

### Step 2: Establish SEA-RAFT Baseline Metrics
```bash
python -m darkflow.evaluation.evaluate \
    --config darkflow/configs/combined.yaml \
    --split val \
    --severity S1 S2 S3 S4 \
    --baseline-only \
    --device cuda
```

### Step 3: Train DarkFlow-X
```bash
python -m darkflow.training.train \
    --config darkflow/configs/combined.yaml \
    --batch-size 8 \
    --num-workers 8 \
    --epochs 50 \
    --save-latest-only \
    --device cuda
```

### Step 4: Evaluate the Trained Model
```bash
# Evaluate on Validation split
python -m darkflow.evaluation.evaluate \
    --config darkflow/configs/combined.yaml \
    --checkpoint training/checkpoints_combined/darkflow_best.pt \
    --split val \
    --severity S1 S2 S3 S4 \
    --baseline-searaft \
    --batch-size 8 \
    --device cuda

# Evaluate on Held-Out Test split (Unseen Scenes)
python -m darkflow.evaluation.evaluate \
    --config darkflow/configs/combined.yaml \
    --checkpoint training/checkpoints_combined/darkflow_best.pt \
    --split test \
    --severity S1 S2 S3 S4 \
    --baseline-searaft \
    --batch-size 8 \
    --device cuda
```

### Step 5: Consolidate & Archive All Benchmarks
To parse all evaluation runs, isolate the golden publication benchmarks, generate summary tables, and create a single compressed backup:

```bash
python -m darkflow.evaluation.aggregate_results --create-backup
```

Outputs will be saved in:
* `results/official_benchmarks/` — Filtered authoritative JSON files.
* `results/consolidated/official_publication_report.md` — Consolidated Markdown summary report.
* `results/consolidated/official_publication_summary.csv` — CSV summary for Excel/plotting.
* `results/consolidated/darkflow_benchmarks_backup_<timestamp>.tar.gz` — Standalone compressed backup.

---

## 7. Testing & Quality Assurance

Run the test suite to verify metric calculations and model architectures:

```bash
# Test numerical evaluation metrics
pytest tests/test_evaluation_metrics.py

# Test network forward passes and shape handling
pytest tests/test_models.py
```

---

## License & Acknowledgements
This project is built upon the foundational optical flow architecture of **SEA-RAFT** (NeurIPS 2024 / Spring). We thank the authors for releasing their model checkpoints and core implementations.
