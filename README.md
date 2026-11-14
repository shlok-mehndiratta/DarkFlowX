# DarkFlow-X: Optical Flow Under Severe Illumination Corruptions

DarkFlow-X is an observability-guided optical flow refinement and evaluation framework designed to investigate and improve optical flow performance under adverse illumination conditions. It builds on the SEA-RAFT architecture and introduces an explicit auxiliary observability estimation network alongside a threshold-gated residual flow refinement network.

---

## 1. Project Overview

Standard deep optical flow architectures rely heavily on brightness constancy and clear spatial image gradients. Under extreme real-world lighting, these assumptions break down:
* **Extreme Darkness & Photon Starvation:** When photon counts drop near the sensor read-noise floor, visual signal is overwhelmed by noise, causing spatial gradients to collapse ($\nabla I \approx 0$).
* **Optical Glare & Lens Flares:** Moving light sources produce bright caustics and halo rings that distract correlation volumes, causing networks to track the flare rather than underlying surfaces.
* **Sensor Saturation & Clipping:** Overexposed regions saturate at sensor ceiling values ($I = 1.0$), eliminating fine texture and local motion cues.
* **Simultaneous Multi-Corruption:** In real-world adverse scenarios (e.g., nighttime driving with oncoming headlights), darkness, glare, and sensor clipping frequently occur together.

DarkFlow-X addresses these regimes through:
1. **Physical Corruption Modeling:** An optical-domain degradation engine applying physically ordered corruptions (gamma linearization, optical attenuation, Poisson shot noise, Gaussian read noise, optical glare caustics, and sensor saturation clipping).
2. **Auxiliary Observability Network (`ObservabilityNet`):** A dilated residual convolutional network predicting a continuous observability map $M_{\text{obs}} \in [0, 1]$ indicating where local evidence remains reliable.
3. **Threshold-Gated Flow Refinement (`FlowRefinementNet`):** A dilated residual CNN that diffuses motion cues from surrounding observable boundaries into corrupted regions, while using a threshold gate to protect observable pixels from unwanted degradation.

---

## 2. Repository Structure & File-Wise Guide

The codebase is organized into modular packages under `darkflow/`, along with inference scripts in `models/` and unit tests in `tests/`:

```text
DarkFlowX/
│
├── darkflow/
│   ├── configs/                    # YAML configuration files
│   │   ├── darkflow.yaml           # Darkness corruption track settings
│   │   ├── glare.yaml              # Optical glare track settings
│   │   ├── saturation.yaml         # Sensor clipping track settings
│   │   └── combined.yaml           # Combined multi-corruption challenge settings
│   │
│   ├── corruptions/                # Physics-based corruption engine
│   │   ├── seeds.py                # Deterministic PRNG seeding via SHA-256 and PCG64
│   │   ├── linearize.py            # sRGB <-> linear optical intensity conversion
│   │   ├── darkness.py             # Exposure attenuation, Poisson shot & Gaussian read noise
│   │   ├── glare.py                # Scene-attached and camera-fixed optical glare modeling
│   │   ├── clipping.py             # Quantile-based sensor saturation clipping
│   │   ├── combined.py             # Full physical optical pipeline combination
│   │   ├── gt_mask.py              # Ground-truth lost evidence mask computation
│   │   ├── flow_io.py              # Middlebury .flo format file reader/writer
│   │   └── __init__.py             # Unified corruption API entry point
│   │
│   ├── features/                   # Spatial and temporal feature extractors
│   │   ├── gradient.py             # Grayscale Sobel gradient magnitude calculation
│   │   └── localised_norm.py       # Local temporal difference norm across spatial windows
│   │
│   ├── models/                     # Neural network architectures
│   │   ├── observability_net.py    # Dilated residual CNN predicting observability map M_obs
│   │   └── flow_refinement_net.py  # Dilated residual CNN predicting gated residual delta_flow
│   │
│   ├── pipeline/                   # Offline tensor precomputation scripts
│   │   ├── generate_searaft.py     # Precomputes baseline SEA-RAFT flow fields (.npy)
│   │   ├── generate_features.py    # Precomputes gradient and localized norm features (.npy)
│   │   └── prepare_targets.py      # Generates ground-truth observability targets (.npy)
│   │
│   ├── training/                   # Model training and optimization
│   │   ├── dataset.py              # PyTorch Dataset loading precomputed offline tensors
│   │   ├── losses.py               # Joint multi-task loss, dual-anchor flow loss, L2 reg
│   │   ├── train.py                # Training loop with cosine LR annealing & validation tracking
│   │   └── validate_data.py        # Sanity check verifying tensor shapes and finite values
│   │
│   ├── evaluation/                 # Metrics and evaluation tooling
│   │   ├── metrics.py              # Pure NumPy/PyTorch metrics (EPE, Fl-all, AUSE, Bootstrap CI)
│   │   ├── evaluate.py             # Evaluation CLI across splits and severity levels
│   │   ├── aggregate_results.py    # Report aggregator and backup packager
│   │   ├── export_visuals.py       # Colorized flow and error visualization generator
│   │   └── export_modular_assets.py# Modular sample exporter for qualitative review
│   │
│   ├── datasets/                   # Low-level dataset loaders
│   │   └── darkness_dataset.py     # Raw dataset parser for paired frames and .flo files
│   │
│   └── utils/                      # Helper utilities
│       └── flow_io.py              # Optical flow array I/O and conversion helpers
│
├── models/                         # Baseline inference scripts
│   ├── infer_sea_raft.py           # Standalone SEA-RAFT single-pair inference wrapper
│   └── run_searaft_sintel.py       # Batch inference runner for Sintel benchmark sequences
│
├── tests/                          # Automated unit test suite
│   ├── test_corruptions.py         # Tests for corruption engine, seeds, and masks
│   ├── test_models.py              # Tests for architecture, zero-init, gating, and loss backward
│   └── test_evaluation_metrics.py  # Tests for numerical correctness of evaluation metrics
│
├── checkpoints/                    # Directory for pretrained model weights
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

### Detailed Component Descriptions

#### `darkflow/corruptions/` (Physical Corruption Engine)
* **`seeds.py`**: Ensures all synthetic corruptions are deterministic and reproducible. Generates NumPy PCG64 random state instances keyed by a SHA-256 hash of `(dataset, scene, frame, family, level)`.
* **`linearize.py`**: Converts non-linear sRGB images ($I_{\text{sRGB}} \in [0, 1]$) into linear optical space ($x = I^{2.2}$) before applying physical optics, and maps linear results back ($I = \text{clip}(x, 0, 1)^{1/2.2}$) with 8-bit quantization.
* **`darkness.py`**: Implements optical attenuation factors $r \in \{1, 1/4, 1/16, 1/64, 1/256\}$ for levels S0 through S4, followed by Poisson photon shot noise ($K = 4000\text{ e}^-$) and additive Gaussian read noise ($\sigma_r = 3.0\text{ e}^-$).
* **`glare.py`**: Simulates optical lens glare with Gaussian core hotspots and diffuse halos. Glare sources can be scene-attached (warped by ground-truth optical flow) or camera-fixed.
* **`clipping.py`**: Implements sensor saturation by scaling linear intensity so that a target fraction $p \in \{0.05, 0.15, 0.30, 0.50\}$ of pixels reaches sensor saturation ceiling ($1.0$).
* **`combined.py`**: Chains all corruption steps in physically ordered sequence: Linearize $\to$ Optical attenuation & Glare $\to$ Poisson/Gaussian sensor noise $\to$ Digital gain $\to$ Sensor clipping $\to$ De-linearize.
* **`gt_mask.py`**: Computes ground-truth lost evidence masks for evaluation. A pixel is flagged as lost if expected SNR $< 1.0$, glare intensity exceeds 50% of the signal, or any color channel clips at $\ge 0.98$. Incorporates forward optical flow warping to account for correspondence loss.

#### `darkflow/models/` (Model Architectures)
* **`observability_net.py` (`ObservabilityNet`)**:
  * Input: 2 channels (grayscale Sobel gradient magnitude and localized temporal norm).
  * Architecture: 4 dilated residual blocks with dilation rates $[1, 2, 4, 8]$, reaching an effective receptive field of $\approx 45\text{ pixels}$.
  * Output: Continuous observability prediction $M_{\text{obs}} \in [0, 1]$ via Sigmoid activation.
* **`flow_refinement_net.py` (`FlowRefinementNet`)**:
  * Input: 5 channels ($F_{\text{sea}}$, gradient magnitude, localized norm, and detached $M_{\text{obs}}$).
  * Architecture: 5 dilated residual blocks with dilation rates $[1, 2, 4, 8, 16]$, expanding the receptive field beyond $125\text{ pixels}$ to diffuse motion from observable borders into corrupted patches.
  * Zero-Initialization: Head convolution weights and biases are initialized to zero, guaranteeing that at initialization step 0, $\Delta F = 0$ and $F_{\text{pred}} = F_{\text{sea}}$.
  * Threshold Gating: $\text{gate} = \text{ReLU}((\tau - M_{\text{obs}})/\tau)^p$ with $\tau = 0.5$. For observable pixels ($M_{\text{obs}} \ge 0.5$), the gate is zero, preserving baseline flow. In corrupted regions ($M_{\text{obs}} < 0.5$), the gate smoothly blends the residual correction.

#### `darkflow/training/` (Training & Losses)
* **`losses.py`**:
  * `FlowLoss`: Computes mean end-point error (EPE) against ground truth.
  * `ObservabilityLoss`: Computes MSE, BCE, or Smooth L1 between predicted $M_{\text{obs}}$ and target $M_{\text{obs}}^{\text{gt}}$.
  * `JointLoss`: Combines observability loss, dual-anchor flow loss (global EPE anchor plus focused low-observability EPE), and optional L2 regularization on $\Delta F$ to prevent hallucinating motion bias in dark regions.
* **`train.py`**:
  * Manages the training loop with Cosine Annealing learning rate schedule, AdamW optimizer, gradient clipping, validation monitoring, and checkpoint saving.

#### `darkflow/evaluation/` (Evaluation Suite)
* **`metrics.py`**:
  * Mean End-Point Error (mEPE) and per-pixel EPE maps.
  * Outlier percentages at thresholds: PX-1, PX-3, PX-5.
  * KITTI Fl-all outlier percentage ($E > 3.0\text{ px}$ and $E / ||F_{\text{gt}}|| > 0.05$).
  * Regional EPE partitioned by low-observability vs. observable pixels.
  * Area Under the Sparsification Error curve (AUSE).
  * Paired bootstrap confidence intervals for statistical comparison.
* **`evaluate.py`**:
  * Evaluates checkpoints against baseline SEA-RAFT across splits and severities, logging structured JSON outputs.

---

## 3. Dataset Setup & Scene Splits

Experiments are based on the **MPI Sintel** dataset under clean passes, partitioned across scenes into fixed non-overlapping sets:

* **Training Split (15 scenes, 666 frame pairs):**
  `alley_1`, `ambush_2`, `ambush_5`, `ambush_6`, `ambush_7`, `bamboo_2`, `bandage_1`, `bandage_2`, `cave_4`, `market_5`, `market_6`, `shaman_3`, `sleeping_2`, `temple_2`, `temple_3`.
  At 4 corrupted severity levels (S1–S4), this yields $666 \times 4 = \mathbf{2{,}664}$ training pairs.
* **Validation Split (3 scenes, 130 frame pairs):**
  `alley_2`, `ambush_4`, `bamboo_1`.
  Yields $130 \times 4 = \mathbf{520}$ validation pairs.
* **Held-Out Test Split (5 scenes, 245 frame pairs):**
  `cave_2`, `market_2`, `mountain_1`, `shaman_2`, `sleeping_1`.
  Yields $245 \times 4 = \mathbf{980}$ evaluation pairs.

### Severity Levels
* **S0**: Clean uncorrupted frames (identity).
* **S1**: Mild degradation (attenuation $1/4$, 1 glare source, 5% clipped).
* **S2**: Moderate degradation (attenuation $1/16$, 2 glare sources, 15% clipped).
* **S3**: Severe degradation (attenuation $1/64$, 3 glare sources, 30% clipped).
* **S4**: Extreme degradation (attenuation $1/256$, 4 glare sources, 50% clipped).

---

## 4. Workflow & Usage

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/shlok-mehndiratta/DarkFlowX.git
cd DarkFlowX

# Set up virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Offline Feature Precomputation

To accelerate training, features and baseline flows are precomputed once and cached as `.npy` arrays on disk:

```bash
# Precompute baseline SEA-RAFT flow fields
python3 -m darkflow.pipeline.generate_searaft --config darkflow/configs/combined.yaml --split all

# Precompute spatial gradient and localized norm features
python3 -m darkflow.pipeline.generate_features --config darkflow/configs/combined.yaml --split all

# Generate ground-truth observability targets
python3 -m darkflow.pipeline.prepare_targets --config darkflow/configs/combined.yaml --split all
```

Verify cached data consistency prior to training:
```bash
python3 -m darkflow.training.validate_data --config darkflow/configs/combined.yaml --split train
```

### 3. Model Training

Train the ObservabilityNet and FlowRefinementNet jointly:

```bash
python3 -m darkflow.training.train \
    --config darkflow/configs/combined.yaml \
    --batch-size 8 \
    --num-workers 4 \
    --epochs 50 \
    --device cuda
```

To configure gate behavior (e.g. quadratic gate $p = 2.0$ for stricter protection):
```bash
python3 -m darkflow.training.train \
    --config darkflow/configs/combined.yaml \
    --gate-power 2.0 \
    --batch-size 8 \
    --epochs 50 \
    --device cuda
```

### 4. Evaluation

Evaluate a trained checkpoint against the baseline across validation or test splits:

```bash
# Evaluate on validation split
python3 -m darkflow.evaluation.evaluate \
    --config darkflow/configs/combined.yaml \
    --checkpoint checkpoints/darkflow_best.pt \
    --split val \
    --severity S1 S2 S3 S4 \
    --baseline-searaft \
    --device cuda

# Evaluate on held-out test split
python3 -m darkflow.evaluation.evaluate \
    --config darkflow/configs/combined.yaml \
    --checkpoint checkpoints/darkflow_best.pt \
    --split test \
    --severity S1 S2 S3 S4 \
    --baseline-searaft \
    --device cuda
```

### 5. Running Automated Unit Tests

Run the complete test suite to verify the corruption engine, model architectures, gating contracts, and metric formulations:

```bash
pytest tests/ -v
```

All 46 unit tests cover:
* Deterministic seeding and range preservation in corruptions.
* Mathematical zero-initialization guarantee of residual refinement.
* Observability threshold gating and gradient detachment.
* Loss backward pass and parameter gradient isolation.
* Numerical correctness of optical flow and uncertainty metrics.

---

## 5. Acknowledgements

This research builds upon the foundational architecture of **SEA-RAFT** (Wang et al., ECCV 2024 / Spring). We thank the authors for open-sourcing their model weights and codebase.
