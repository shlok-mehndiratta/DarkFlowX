# DarkFlow-X — Complete Pipeline

## 1. Project Overview

**DarkFlow-X: Optical Flow Under Extreme Low Light and Glare**

DarkFlow-X is designed to improve optical-flow estimation under adverse illumination conditions, particularly:

- Extreme darkness
- Strong glare
- Saturation
- Illumination changes
- Regions where brightness constancy becomes unreliable

The core idea is to use **SEA-RAFT** as the initial flow estimator and then learn an illumination-aware refinement network guided by image-derived features and a learned observability map.

---

## 2. Overall Pipeline

```text
Darkness Dataset
      │
      ├── Frame 1
      ├── Frame 2
      └── Ground-Truth Flow
              │
              ▼
        ┌─────────────┐
        │  SEA-RAFT   │
        └─────────────┘
              │
              ▼
         F_sea (2 ch)
              │
              ├─────────────────────────────┐
              │                             │
              ▼                             ▼
       Compute EPE                     Image Pair
   against Ground Truth                    │
              │                            │
              ▼                            ├── Gradient
        M_obs_GT                         │
     (training target)                    └── Localised Norm
                                           │
                                           ▼
                                  Observability Network
                                           │
                                           ▼
                                      M_obs_pred
                                           │
                    ┌──────────────────────┴──────────────────────┐
                    │                                             │
                    ▼                                             ▼
               F_sea (2)                                      Features
            Gradient (1)                                  + M_obs_pred (1)
        Localised Norm (1)                                       │
                    │                                             │
                    └──────────────────────┬──────────────────────┘
                                           ▼
                                  Flow Refinement Network
                                           │
                                           ▼
                                        F_pred
                                           │
                                           ▼
                                Compare with F_gt
                                           │
                                           ▼
                                      Joint Loss
```

---

# 3. Dataset

## 3.1 Dataset Structure

The expected dataset root contains five illumination severity levels:

```text
darkness/
├── S0/
├── S1/
├── S2/
├── S3/
└── S4/
```

Each severity contains the same set of scenes and frame pairs.

Each pair directory contains:

```text
pair/
├── frame_01.png
├── frame_02.png
└── flow_gt.flo
```

Expected image resolution:

```text
Height = 436
Width  = 1024
```

Ground-truth optical flow:

```text
[H, W, 2]
```

where the two channels represent horizontal and vertical flow.

---

# 4. Dataset Split

The dataset is split at the **scene level** to prevent scene leakage.

## Training Scenes

```text
alley_1
ambush_2
ambush_5
ambush_6
ambush_7
bamboo_2
bandage_1
bandage_2
cave_4
market_5
market_6
shaman_3
sleeping_2
temple_2
temple_3
```

## Validation Scenes

```text
alley_2
ambush_4
bamboo_1
```

## Test Scenes

```text
cave_2
market_2
mountain_1
shaman_2
sleeping_1
```

All five severity levels are used within each split.

---

# 5. Stage 1 — SEA-RAFT Flow Generation

SEA-RAFT is used as the initial optical-flow estimator.

For every image pair:

```text
Frame 1 ──┐
          ├──> SEA-RAFT ──> F_sea
Frame 2 ──┘
```

The existing SEA-RAFT implementation is used from:

```text
models/infer_sea_raft.py
third_party/SEA-RAFT/
```

Checkpoint:

```text
checkpoints/sea_raft_spring_M/model.safetensors
```

The cached SEA-RAFT flow is stored as:

```text
results/darkflow/searaft/
├── train/
├── val/
└── test/
```

with the structure:

```text
<split>/<severity>/<scene>/<pair>.npy
```

Flow is stored as:

```text
[H, W, 2]
```

---

## Run SEA-RAFT Generation

From the project root:

```bash
python -m darkflow.pipeline.generate_searaft --split train
```

Validation:

```bash
python -m darkflow.pipeline.generate_searaft --split val
```

Test:

```bash
python -m darkflow.pipeline.generate_searaft --split test
```

All splits:

```bash
python -m darkflow.pipeline.generate_searaft --split all
```

For a particular severity:

```bash
python -m darkflow.pipeline.generate_searaft --split train --severity S4
```

To overwrite existing cached predictions:

```bash
python -m darkflow.pipeline.generate_searaft --split train --overwrite
```

---

# 6. Stage 2 — Observability Ground Truth

The SEA-RAFT prediction is compared against the actual ground-truth flow.

For every pixel:

\[
E(x,y)=\left\|F_{SEA}(x,y)-F_{GT}(x,y)\right\|_2
\]

The observability target is then computed as:

\[
M_{obs}^{GT}(x,y)
=
\exp
\left(
-\frac{E(x,y)^2}{2\sigma^2}
\right)
\]

where:

```text
sigma = 1.0
```

Interpretation:

```text
M_obs_GT ≈ 1  → reliable / observable region
M_obs_GT ≈ 0  → unreliable / poorly observable region
```

Important:

**`M_obs_GT` is a training target only. It is never provided as an input to the model.**

---

## Run Target Generation

```bash
python -m darkflow.pipeline.prepare_targets --split train
```

Validation:

```bash
python -m darkflow.pipeline.prepare_targets --split val
```

Test:

```bash
python -m darkflow.pipeline.prepare_targets --split test
```

All:

```bash
python -m darkflow.pipeline.prepare_targets --split all
```

Outputs:

```text
results/darkflow/targets/M_obs_gt/
├── train/
├── val/
└── test/
```

---

# 7. Stage 3 — Image Feature Generation

Two image-derived features are generated.

## 7.1 Gradient

The gradient feature represents local spatial intensity variation.

A grayscale image is obtained using:

\[
I_{gray}
=
0.299R + 0.587G + 0.114B
\]

Sobel operators are then used to obtain the gradient magnitude.

Output:

```text
Gradient
```

Shape:

```text
[H, W]
```

---

## 7.2 Localised Norm

The current implementation uses a local temporal image-difference norm.

For two consecutive images:

\[
D = I_2-I_1
\]

A local neighborhood is used to compute the mean squared difference:

\[
N_{local}
=
\sqrt{
\operatorname{mean}_{\mathcal{N}}(D^2)
}
\]

Current neighborhood kernel:

```text
7 × 7
```

The implementation is deliberately isolated so that the definition can be replaced later if the final research formulation changes.

---

## Generate Features

Training:

```bash
python -m darkflow.pipeline.generate_features --split train
```

Validation:

```bash
python -m darkflow.pipeline.generate_features --split val
```

Test:

```bash
python -m darkflow.pipeline.generate_features --split test
```

All:

```bash
python -m darkflow.pipeline.generate_features --split all
```

Outputs:

```text
results/darkflow/features/
├── train/
│   └── <severity>/<scene>/
│       ├── gradient/
│       └── localised_norm/
├── val/
└── test/
```

---

# 8. Stage 4 — Cached Data Validation

Before training, all generated components are checked for:

- Correct spatial resolution
- Correct channel count
- Finite values
- Valid feature ranges
- Matching sample structure
- Correct split assignment

Run:

```bash
python -m darkflow.training.validate_data --split train --max-samples 50
```

Validation:

```bash
python -m darkflow.training.validate_data --split val --max-samples 50
```

Test:

```bash
python -m darkflow.training.validate_data --split test --max-samples 50
```

Specific severity:

```bash
python -m darkflow.training.validate_data \
    --split train \
    --severity S4 \
    --max-samples 50
```

---

# 9. Model Architecture

DarkFlow-X contains two neural networks.

## 9.1 Observability Network

The auxiliary network receives:

```text
Gradient         → 1 channel
Localised Norm   → 1 channel
```

Therefore:

```text
Input = 2 channels
```

The network predicts:

```text
M_obs_pred
```

with:

```text
Output = 1 channel
Range = [0, 1]
```

Architecture:

```text
Gradient ─────────┐
                  ├──> ObservabilityNet ──> M_obs_pred
Localised Norm ───┘
```

---

# 10. Flow Refinement Network

The main network receives five channels:

```text
SEA-RAFT Flow       → 2 channels
Gradient            → 1 channel
Localised Norm      → 1 channel
M_obs_pred          → 1 channel
```

Therefore:

```text
Total input = 5 channels
```

The network predicts:

```text
F_pred
```

with:

```text
Output = 2 channels
```

Architecture:

```text
F_sea ───────────────┐
Gradient ────────────┤
Localised Norm ──────┤
M_obs_pred ──────────┤
                     ▼
             FlowRefinementNet
                     │
                     ▼
                  F_pred
```

---

# 11. Complete Forward Pass

For a training sample:

```text
Frame 1
Frame 2
   │
   ├───────────────> Gradient
   │
   └───────────────> Localised Norm

Frame 1 + Frame 2
       │
       ▼
   SEA-RAFT
       │
       ▼
     F_sea
       │
       ├─────────────────────┐
       │                     │
       ▼                     ▼
   Auxiliary Network     Flow Network
       │                     │
       ▼                     │
 M_obs_pred ────────────────┘
                             │
                             ▼
                          F_pred
```

Ground-truth flow and observability ground truth are used only for supervision.

---

# 12. Loss Functions

## 12.1 Flow Loss

The flow loss is the mean endpoint error:

\[
L_{flow}
=
\operatorname{mean}
\left(
\left\|
F_{pred}-F_{GT}
\right\|_2
\right)
\]

---

## 12.2 Observability Loss

The observability prediction is compared against the continuous ground-truth observability map:

\[
L_{obs}
=
\operatorname{MSE}
\left(
M_{obs}^{pred},
M_{obs}^{GT}
\right)
\]

---

## 12.3 Joint Loss

The final objective is:

\[
L_{total}
=
\lambda_{obs}L_{obs}
+
\lambda_{flow}L_{flow}
\]

Current default:

```text
lambda_obs  = 1.0
lambda_flow = 1.0
```

---

# 13. Leakage Prevention

The following rule is critical.

### Allowed model inputs

```text
F_sea
Gradient
Localised Norm
M_obs_pred
```

### Training targets

```text
F_gt
M_obs_gt
```

### Never provide to the model

```text
F_gt
M_obs_gt
```

during the forward pass.

In particular:

```text
M_obs_gt ──X──> Flow Refinement Network
```

Instead:

```text
Gradient + Localised Norm
             │
             ▼
      ObservabilityNet
             │
             ▼
        M_obs_pred
             │
             ▼
      Flow RefinementNet
```

This ensures that the model learns to estimate observability rather than directly receiving the answer.

---

# 14. Training Dataset Interface

The training dataset returns:

```python
{
    "f_sea": Tensor [2, H, W],
    "gradient": Tensor [1, H, W],
    "localised_norm": Tensor [1, H, W],
    "m_obs_gt": Tensor [1, H, W],
    "flow_gt": Tensor [2, H, W],
    "severity": str,
    "scene": str,
    "pair": str,
}
```

`M_obs_pred` is intentionally not part of the dataset because it is produced by the Observability Network.

---

# 15. Training

Training is performed using:

```text
ObservabilityNet
        +
FlowRefinementNet
        +
JointLoss
```

The optimizer currently uses AdamW.

Training performs:

```text
Forward Pass
      │
      ├── M_obs_pred
      │
      └── F_pred
              │
              ▼
         Joint Loss
              │
              ▼
          Backward Pass
              │
              ▼
          AdamW Step
```

Training command:

```bash
python -m darkflow.training.train
```

Training configuration should be adjusted according to the available GPU memory and the final experiment settings.

---

# 16. Configuration

Main configuration:

```text
darkflow/configs/darkflow.yaml
```

Important settings include:

```yaml
dataset:
  root: "PATH/TO/darkness"
```

Severities:

```yaml
severities:
  - S0
  - S1
  - S2
  - S3
  - S4
```

Image resolution:

```yaml
image_height: 436
image_width: 1024
```

SEA-RAFT checkpoint:

```yaml
searaft:
  checkpoint:
    "checkpoints/sea_raft_spring_M/model.safetensors"
```

Observability parameter:

```yaml
observability:
  sigma: 1.0
```

Localised Norm:

```yaml
features:
  localised_norm:
    enabled: true
    kernel_size: 7
```

---

# 17. GPU Setup

The real dataset and GPU execution are expected to be performed on the machine containing the Darkness dataset.

Update:

```yaml
dataset:
  root: "/absolute/path/to/darkness"
```

For CUDA:

```yaml
searaft:
  device: "cuda"
```

The appropriate PyTorch CUDA environment must be installed on the GPU machine.

---

# 18. Recommended Execution Order

The complete pipeline should be executed in this order:

```text
1. Configure dataset path
          │
          ▼
2. Generate SEA-RAFT predictions
          │
          ▼
3. Generate M_obs_GT
          │
          ▼
4. Generate Gradient + Localised Norm
          │
          ▼
5. Validate cached dataset
          │
          ▼
6. Train ObservabilityNet + FlowRefinementNet
          │
          ▼
7. Validate on validation scenes
          │
          ▼
8. Evaluate on held-out test scenes
          │
          ▼
9. Compare against baseline
          │
          ▼
10. Perform ablation experiments
```

---

# 19. Quick Start

From a clean checkout:

```bash
git clone git@github.com:shlok-mehndiratta/DarkFlowX.git
cd DarkFlow-X
```

Activate the environment:

```bash
source venv/bin/activate
```

Set the dataset path in:

```text
darkflow/configs/darkflow.yaml
```

Then run:

```bash
python -m darkflow.pipeline.generate_searaft --split train
python -m darkflow.pipeline.generate_searaft --split val
python -m darkflow.pipeline.generate_searaft --split test
```

Generate targets:

```bash
python -m darkflow.pipeline.prepare_targets --split all
```

Generate features:

```bash
python -m darkflow.pipeline.generate_features --split all
```

Validate:

```bash
python -m darkflow.training.validate_data --split train --max-samples 50
python -m darkflow.training.validate_data --split val --max-samples 50
python -m darkflow.training.validate_data --split test --max-samples 50
```

Train:

```bash
python -m darkflow.training.train
```

---

# 20. Important Output Directories

```text
results/darkflow/
│
├── searaft/
│   ├── train/
│   ├── val/
│   └── test/
│
├── targets/
│   └── M_obs_gt/
│       ├── train/
│       ├── val/
│       └── test/
│
└── features/
    ├── train/
    ├── val/
    └── test/
```

These generated outputs are ignored by Git and should not be committed to the repository.

---

# 21. Final Evaluation

The final model should be evaluated on the held-out test scenes:

```text
cave_2
market_2
mountain_1
shaman_2
sleeping_1
```

Evaluation should compare:

```text
SEA-RAFT baseline
        vs
DarkFlow-X refined flow
```

under different illumination severities.

The planned evaluation metrics include:

- Sintel EPE
- KITTI Fl-all
- Occlusion EPE
- Adverse-severity performance
- Calibration / uncertainty-related evaluation where applicable

The test set must remain isolated from training and model-selection decisions.

---

# 22. Baseline and Ablation Experiments

The planned experimental comparisons include:

### Baseline

```text
SEA-RAFT
```

### Full DarkFlow-X

```text
SEA-RAFT
+
Gradient
+
Localised Norm
+
Predicted Observability
+
Flow Refinement
```

### Ablations

Remove one component at a time:

```text
− Gradient
− Localised Norm
− Observability Network
− M_obs_pred
```

Additional experiments can evaluate performance across:

```text
S0
S1
S2
S3
S4
```

to determine how performance changes as illumination becomes increasingly adverse.

---

# 23. Current Implementation Status

The following software components are implemented and locally verified:

```text
✓ Darkness dataset loader
✓ .flo ground-truth flow reader
✓ Dataset scene splits
✓ SEA-RAFT integration
✓ SEA-RAFT flow caching pipeline
✓ M_obs_GT generation
✓ Gradient feature generation
✓ Localised Norm feature generation
✓ Observability Network
✓ Flow Refinement Network
✓ Flow Loss
✓ Observability Loss
✓ Joint Loss
✓ Training Dataset
✓ Training pipeline
✓ Real-data validation pipeline
✓ Configuration system
✓ Leakage-safe model interface
```

Local verification has confirmed:

```text
✓ Python compilation
✓ Package imports
✓ SEA-RAFT integration
✓ Dataset/model tensor shapes
✓ Forward pass
✓ Joint loss
✓ Backward pass
✓ AdamW optimizer step
```

---

# 24. Research Status

The **software pipeline is implemented and locally verified**.

However, the research experiment is considered complete only after:

```text
Real dataset
      │
      ▼
SEA-RAFT inference
      │
      ▼
Target + feature generation
      │
      ▼
Real-data training
      │
      ▼
Validation
      │
      ▼
Held-out test evaluation
      │
      ▼
Baseline comparison
      │
      ▼
Ablation studies
```

have been completed.

Therefore, successful local smoke tests should not be interpreted as final experimental validation.

---

# 25. Important Research Note

The current **Localised Norm** implementation is a provisional implementation of the intended feature definition.

It is isolated in:

```text
darkflow/features/localised_norm.py
```

so that the formulation can be modified independently if the final research definition changes.

The remainder of the pipeline should not depend on the internal implementation details of this feature.

---

# 26. Repository Structure

```text
DarkFlow-X/
│
├── darkflow/
│   ├── configs/
│   │   └── darkflow.yaml
│   │
│   ├── datasets/
│   │   └── darkness_dataset.py
│   │
│   ├── features/
│   │   ├── gradient.py
│   │   └── localised_norm.py
│   │
│   ├── models/
│   │   ├── observability_net.py
│   │   └── flow_refinement_net.py
│   │
│   ├── pipeline/
│   │   ├── generate_searaft.py
│   │   ├── prepare_targets.py
│   │   └── generate_features.py
│   │
│   ├── training/
│   │   ├── dataset.py
│   │   ├── losses.py
│   │   ├── train.py
│   │   └── validate_data.py
│   │
│   └── utils/
│       └── flow_io.py
│
├── models/
│   ├── infer_sea_raft.py
│   └── run_searaft_sintel.py
│
├── third_party/
│   └── SEA-RAFT/
│
├── checkpoints/
│   └── sea_raft_spring_M/
│
├── results/
│
├── requirements.txt
└── Pipeline.md
```

---

# 27. Summary

DarkFlow-X follows the following core principle:

> **Use SEA-RAFT to provide an initial flow estimate, explicitly identify where that estimate is unreliable under adverse illumination, and learn to refine the flow using illumination-aware image features and predicted observability.**

The model therefore separates:

```text
Initial Flow Estimation
        ↓
Observability Estimation
        ↓
Flow Refinement
```

while keeping ground-truth information strictly within the supervision pathway.

The final objective is to obtain more reliable optical flow in regions where conventional photometric assumptions break down because of darkness, glare, saturation, and related illumination effects.
