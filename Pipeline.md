# DarkFlow-X — Complete Pipeline & Run Guide

This document is a complete handoff and execution guide for **DarkFlow-X**.

If you are running this project on a new machine, follow this document from top to bottom. You should not need to understand the entire research project before running the pipeline.

---

# 1. What is DarkFlow-X?

**DarkFlow-X: Optical Flow Under Extreme Low Light and Glare**

The project aims to improve optical-flow estimation when normal brightness-constancy assumptions become unreliable because of:

- Extreme darkness
- Glare
- Saturation
- Severe illumination changes
- Poorly observable image regions

The pipeline uses **SEA-RAFT** to generate an initial optical-flow estimate and then learns to refine that flow using image features and a learned observability map.

The overall idea is:

```text
Two Consecutive Images
        │
        ├──────────────────────┐
        │                      │
        ▼                      ▼
     SEA-RAFT              Image Features
        │                  ├── Gradient
        │                  └── Localised Norm
        │
        ▼                      │
     F_sea                     │
        │                      ▼
        │              Observability Network
        │                      │
        │                      ▼
        │                 M_obs_pred
        │                      │
        └──────────────┬───────┘
                       ▼
              Flow Refinement Network
                       │
                       ▼
                    F_pred
                       │
                       ▼
                  Final Flow
```

The important distinction is:

```text
SEA-RAFT       = initial flow estimate
M_obs_pred     = learned estimate of where flow is reliable
FlowRefinement = corrects/refines the initial flow
```

---

# 2. What You Need Before Starting

You need a machine with:

- Python 3.11+ recommended
- PyTorch
- A CUDA-capable GPU for actual training/inference
- The DarkFlow-X repository
- The Darkness dataset
- SEA-RAFT checkpoint

The repository already contains the SEA-RAFT implementation and required model checkpoint structure.

---

# 3. Clone the Repository

Clone the repository:

```bash
git clone git@github.com:shlok-mehndiratta/DarkFlowX.git
cd DarkFlow-X
```

Checkout the complete pipeline branch:

```bash
git checkout Full-Pipeline
```

If the branch is named differently on GitHub, use the branch name provided by the project owner.

---

# 4. Repository Structure

The important parts of the repository are:

```text
DarkFlow-X/
│
├── darkflow/
│   │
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
├── Pipeline.md
└── requirements.txt
```

---

# 5. Where to Put the Dataset

This is the most important setup step.

The **Darkness dataset should NOT be placed inside the `darkflow/` Python package.**

You can store it anywhere on the GPU machine.

For example:

```text
/home/user/datasets/darkness/
```

or:

```text
/data/darkness/
```

The exact location does not matter.

What matters is that the path is correctly entered in:

```text
darkflow/configs/darkflow.yaml
```

For example:

```yaml
dataset:
  root: "/home/user/datasets/darkness"
```

---

# 6. Expected Darkness Dataset Structure

The dataset root should contain the five severity levels:

```text
darkness/
├── S0/
├── S1/
├── S2/
├── S3/
└── S4/
```

Each severity contains the dataset scenes.

The pipeline expects each frame pair to contain:

```text
pair_directory/
├── frame_01.png
├── frame_02.png
└── flow_gt.flo
```

Therefore, conceptually:

```text
darkness/
│
├── S0/
│   ├── alley_1/
│   │   ├── pair_001/
│   │   │   ├── frame_01.png
│   │   │   ├── frame_02.png
│   │   │   └── flow_gt.flo
│   │   ├── pair_002/
│   │   └── ...
│   │
│   ├── alley_2/
│   └── ...
│
├── S1/
├── S2/
├── S3/
└── S4/
```

The exact existing folder naming should be preserved. **Do not rename dataset folders just to match this example.**

The dataset loader discovers the configured samples and expects:

```text
frame_01.png
frame_02.png
flow_gt.flo
```

for each pair.

---

# 7. Dataset Resolution

The expected image resolution is:

```text
Height = 436
Width  = 1024
```

Therefore:

```text
Frame 1 : [436, 1024]
Frame 2 : [436, 1024]
Flow GT : [436, 1024, 2]
```

The flow file contains two channels:

```text
channel 0 = horizontal flow (u)
channel 1 = vertical flow (v)
```

---

# 8. Dataset Splits

The project uses **scene-level splitting**.

This is important because the same scene must not appear in both training and test data.

## Training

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

## Validation

```text
alley_2
ambush_4
bamboo_1
```

## Test

```text
cave_2
market_2
mountain_1
shaman_2
sleeping_1
```

All five illumination severities are used:

```text
S0
S1
S2
S3
S4
```

The split configuration is already present in:

```text
darkflow/configs/darkflow.yaml
```

Do not randomly redistribute scenes between train/validation/test.

---

# 9. Configure the Project

Open:

```bash
nano darkflow/configs/darkflow.yaml
```

or:

```bash
vi darkflow/configs/darkflow.yaml
```

The most important setting is:

```yaml
dataset:
  root: "/absolute/path/to/darkness"
```

For example:

```yaml
dataset:
  root: "/data/darkness"
```

For a CUDA GPU machine, make sure the device is:

```yaml
searaft:
  device: "cuda"
```

The SEA-RAFT checkpoint should point to:

```yaml
searaft:
  checkpoint: "checkpoints/sea_raft_spring_M/model.safetensors"
```

---

# 10. Install the Python Environment

Create a virtual environment if required:

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

Upgrade pip:

```bash
pip install --upgrade pip
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Verify Python:

```bash
python --version
```

Verify PyTorch:

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

For the actual pipeline on the GPU machine, CUDA should normally report:

```text
CUDA: True
```

---

# 11. Verify the Repository Before Using the Dataset

Before running anything on the real dataset, perform a basic code check:

```bash
python -m compileall -q darkflow models third_party/SEA-RAFT
```

If there is no error, the Python files compiled successfully.

You can also check the DarkFlow imports:

```bash
python -c "import darkflow; print('DarkFlow-X import: OK')"
```

---

# 12. The Pipeline in One View

The complete execution order is:

```text
                 DARKNESS DATASET
                       │
                       ▼
              ┌─────────────────┐
              │   SEA-RAFT       │
              └─────────────────┘
                       │
                       ▼
                    F_sea
                       │
                       │
              ┌────────┴────────┐
              │                 │
              ▼                 ▼
        Ground Truth       Image Pair
          Flow GT               │
              │                 ├── Gradient
              │                 │
              │                 └── Localised Norm
              │                       │
              ▼                       ▼
          EPE Error          ObservabilityNet
              │                       │
              ▼                       ▼
         M_obs_GT                 M_obs_pred
        (TARGET ONLY)                  │
                                      │
                    ┌─────────────────┘
                    ▼
             FlowRefinementNet
                    │
                    ▼
                  F_pred
                    │
                    ▼
             Compare with F_gt
                    │
                    ▼
                 Loss
                    │
                    ▼
                Training
```

There are three preprocessing stages before training:

```text
Stage 1 → SEA-RAFT predictions
Stage 2 → Observability ground truth
Stage 3 → Image features
```

Then:

```text
Stage 4 → Validate cached data
Stage 5 → Train model
Stage 6 → Evaluate
```

---

# 13. Stage 1 — Generate SEA-RAFT Predictions

## What does this stage do?

For every image pair:

```text
frame_01.png
frame_02.png
```

SEA-RAFT generates an initial optical-flow prediction:

```text
F_sea
```

This prediction is saved to disk so that SEA-RAFT does not need to be run again every time the refinement network is trained.

---

## Script

```text
darkflow/pipeline/generate_searaft.py
```

This script:

1. Loads the configured dataset samples.
2. Loads the SEA-RAFT model.
3. Runs SEA-RAFT on every image pair.
4. Converts the flow to the project's standard format.
5. Saves the prediction as `.npy`.

The SEA-RAFT integration itself is handled through:

```text
models/infer_sea_raft.py
```

and:

```text
third_party/SEA-RAFT/
```

---

# 14. Run Stage 1

Training data:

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

Or generate everything:

```bash
python -m darkflow.pipeline.generate_searaft --split all
```

To process only one severity:

```bash
python -m darkflow.pipeline.generate_searaft \
    --split train \
    --severity S4
```

---

# 15. Where Stage 1 Output Goes

SEA-RAFT predictions are saved under:

```text
results/darkflow/searaft/
```

The structure is:

```text
results/
└── darkflow/
    └── searaft/
        ├── train/
        │   └── S0/
        │       └── scene/
        │           └── pair.npy
        │
        ├── val/
        └── test/
```

Each `.npy` contains:

```text
[H, W, 2]
```

---

# 16. Stage 2 — Generate Observability Ground Truth

## Why do we need this?

SEA-RAFT gives an initial flow estimate:

```text
F_sea
```

We compare it against the actual ground-truth flow:

```text
F_gt
```

The difference tells us where SEA-RAFT is reliable and where it is not.

For each pixel:

```text
E = ||F_sea - F_gt||
```

This error is converted into a continuous observability value:

```text
M_obs_GT = exp(-E² / (2σ²))
```

The current configuration uses:

```text
sigma = 1.0
```

Therefore:

```text
M_obs_GT ≈ 1
```

means the initial flow is reliable at that pixel.

And:

```text
M_obs_GT ≈ 0
```

means the initial flow is unreliable.

---

# 17. Important: M_obs_GT Is NOT a Model Input

This is critical for avoiding data leakage.

The ground-truth observability map:

```text
M_obs_GT
```

is only used as a training target.

It must never be passed into the model.

During training:

```text
Gradient
     +
Localised Norm
     │
     ▼
ObservabilityNet
     │
     ▼
M_obs_pred
```

The model then uses:

```text
M_obs_pred
```

—not `M_obs_GT`—for flow refinement.

---

# 18. Run Stage 2

Training:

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

---

# 19. Stage 2 Output

The observability targets are stored under:

```text
results/darkflow/targets/M_obs_gt/
```

For example:

```text
results/
└── darkflow/
    └── targets/
        └── M_obs_gt/
            ├── train/
            ├── val/
            └── test/
```

Each target is stored as:

```text
.npy
```

with spatial shape:

```text
[436, 1024]
```

and values:

```text
[0, 1]
```

---

# 20. Stage 3 — Generate Image Features

The model uses two image-derived features:

```text
1. Gradient
2. Localised Norm
```

Both are generated before training and cached on disk.

---

# 21. Gradient Feature

Script:

```text
darkflow/features/gradient.py
```

The image is converted to grayscale and a Sobel-based gradient magnitude is calculated.

Conceptually:

```text
RGB Image
    │
    ▼
Grayscale
    │
    ▼
Sobel X + Sobel Y
    │
    ▼
Gradient Magnitude
```

The output is one channel:

```text
[H, W]
```

---

# 22. Localised Norm Feature

Script:

```text
darkflow/features/localised_norm.py
```

The current implementation calculates a local norm based on the difference between the two consecutive images.

Conceptually:

```text
Frame 1
   │
   ├──── Difference ────> Local Average ────> Square Root
   │
Frame 2
```

The current local neighborhood is:

```text
7 × 7
```

This implementation is intentionally isolated so that the feature definition can be changed later without affecting the rest of the pipeline.

---

# 23. Run Stage 3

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

One severity:

```bash
python -m darkflow.pipeline.generate_features \
    --split train \
    --severity S4
```

---

# 24. Stage 3 Output

Features are stored under:

```text
results/darkflow/features/
```

Structure:

```text
results/
└── darkflow/
    └── features/
        ├── train/
        │   └── S0/
        │       └── scene/
        │           ├── gradient/
        │           │   └── pair.npy
        │           │
        │           └── localised_norm/
        │               └── pair.npy
        │
        ├── val/
        └── test/
```

---

# 25. Stage 4 — Validate the Generated Dataset

Do not immediately start training after preprocessing.

First validate that all cached components exist and have matching shapes.

The validation script is:

```text
darkflow/training/validate_data.py
```

It checks:

- SEA-RAFT flow exists
- Ground-truth flow exists
- Gradient exists
- Localised Norm exists
- M_obs_GT exists
- Correct spatial dimensions
- Correct number of channels
- Finite values
- Valid feature ranges
- Correct scene/severity combination

---

# 26. Run Validation

Training:

```bash
python -m darkflow.training.validate_data \
    --split train \
    --max-samples 50
```

Validation:

```bash
python -m darkflow.training.validate_data \
    --split val \
    --max-samples 50
```

Test:

```bash
python -m darkflow.training.validate_data \
    --split test \
    --max-samples 50
```

For a particular severity:

```bash
python -m darkflow.training.validate_data \
    --split train \
    --severity S4 \
    --max-samples 50
```

If validation fails, **do not start training**. Fix the missing/malformed preprocessing output first.

---

# 27. Training Data Flow

Once preprocessing is complete, the training dataset combines:

```text
F_sea
Gradient
Localised Norm
M_obs_GT
F_gt
```

The training dataset is implemented in:

```text
darkflow/training/dataset.py
```

It returns:

```python
{
    "f_sea": [2, H, W],
    "gradient": [1, H, W],
    "localised_norm": [1, H, W],
    "m_obs_gt": [1, H, W],
    "flow_gt": [2, H, W],
}
```

The model itself creates:

```text
M_obs_pred
```

so `M_obs_pred` is not stored in the dataset.

---

# 28. Model 1 — Observability Network

File:

```text
darkflow/models/observability_net.py
```

Input:

```text
Gradient
Localised Norm
```

Therefore:

```text
2 input channels
```

Output:

```text
M_obs_pred
```

with:

```text
1 output channel
```

and values between:

```text
0 and 1
```

Conceptually:

```text
Gradient ─────────────┐
                      ▼
                 ObservabilityNet
                      ▲
                      │
Localised Norm ───────┘
                      │
                      ▼
                 M_obs_pred
```

---

# 29. Model 2 — Flow Refinement Network

File:

```text
darkflow/models/flow_refinement_net.py
```

The refinement network receives:

```text
SEA-RAFT Flow      = 2 channels
Gradient           = 1 channel
Localised Norm     = 1 channel
M_obs_pred         = 1 channel
```

Total:

```text
5 channels
```

It outputs:

```text
F_pred = 2 channels
```

Conceptually:

```text
F_sea ───────────────┐
                     │
Gradient ────────────┤
                     │
Localised Norm ──────┤
                     ▼
M_obs_pred ──────────> FlowRefinementNet
                     │
                     ▼
                  F_pred
```

---

# 30. Why Two Networks?

The architecture separates two tasks.

### Network 1

```text
ObservabilityNet
```

answers:

> "Where is the initial optical-flow estimate likely to be reliable?"

### Network 2

```text
FlowRefinementNet
```

answers:

> "Given the initial flow, image evidence, and estimated reliability, how should the flow be corrected?"

This gives the model an explicit intermediate representation of observability.

---

# 31. Training Loss

There are two losses.

## Flow Loss

The predicted flow is compared against ground truth:

```text
F_pred vs F_gt
```

using endpoint error.

---

## Observability Loss

The predicted observability is compared against:

```text
M_obs_pred vs M_obs_GT
```

using MSE.

---

## Combined Loss

```text
L_total =
    lambda_obs  × L_obs
    +
    lambda_flow × L_flow
```

Current defaults:

```text
lambda_obs  = 1.0
lambda_flow = 1.0
```

The implementation is in:

```text
darkflow/training/losses.py
```

---

# 32. Training Script

Main training script:

```text
darkflow/training/train.py
```

It performs:

```text
Load cached sample
       │
       ▼
ObservabilityNet
       │
       ▼
M_obs_pred
       │
       ▼
FlowRefinementNet
       │
       ▼
F_pred
       │
       ▼
Calculate losses
       │
       ▼
Joint loss
       │
       ▼
Backpropagation
       │
       ▼
AdamW update
```

---

# 33. Start Training

Once all preprocessing and validation steps have succeeded:

```bash
python -m darkflow.training.train
```

Training should be performed on the GPU machine.

Do not run full training on a CPU-only machine.

---

# 34. Training Outputs

Training outputs/checkpoints are intended to remain local and are ignored by Git.

The repository's `.gitignore` excludes:

```text
results/
training/
checkpoints/
```

Do not commit:

- Generated SEA-RAFT predictions
- Generated features
- Generated observability maps
- Training checkpoints
- Large datasets
- Virtual environments

to GitHub.

---

# 35. Important Difference: Code vs Generated Data

The GitHub repository contains the **pipeline code**.

The repository does not need to contain the entire Darkness dataset or generated intermediate outputs.

Think of the project as:

```text
GitHub Repository
        │
        ├── Python Code
        ├── Configuration
        ├── SEA-RAFT
        └── Model Checkpoint
                 │
                 ▼
        Your Local/GPU Machine
                 │
                 ├── Darkness Dataset
                 │
                 └── Generated Results
```

This keeps the repository manageable.

---

# 36. Complete Run Sequence

If everything is configured correctly, the complete sequence is:

## Step 1 — Clone

```bash
git clone git@github.com:shlok-mehndiratta/DarkFlowX.git
cd DarkFlow-X
```

## Step 2 — Checkout pipeline branch

```bash
git checkout Full-Pipeline
```

## Step 3 — Activate environment

```bash
source venv/bin/activate
```

## Step 4 — Configure dataset

Edit:

```text
darkflow/configs/darkflow.yaml
```

Set:

```yaml
dataset:
  root: "/absolute/path/to/darkness"
```

Set CUDA:

```yaml
searaft:
  device: "cuda"
```

---

## Step 5 — Check code

```bash
python -m compileall -q darkflow models third_party/SEA-RAFT
```

---

## Step 6 — Generate SEA-RAFT flow

```bash
python -m darkflow.pipeline.generate_searaft --split train
python -m darkflow.pipeline.generate_searaft --split val
python -m darkflow.pipeline.generate_searaft --split test
```

---

## Step 7 — Generate observability targets

```bash
python -m darkflow.pipeline.prepare_targets --split all
```

---

## Step 8 — Generate features

```bash
python -m darkflow.pipeline.generate_features --split all
```

---

## Step 9 — Validate training data

```bash
python -m darkflow.training.validate_data \
    --split train \
    --max-samples 50
```

---

## Step 10 — Validate validation data

```bash
python -m darkflow.training.validate_data \
    --split val \
    --max-samples 50
```

---

## Step 11 — Validate test data

```bash
python -m darkflow.training.validate_data \
    --split test \
    --max-samples 50
```

---

## Step 12 — Train

```bash
python -m darkflow.training.train
```

---

## Step 13 — Evaluate

After training, evaluate the trained model on the held-out test scenes.

The test scenes are:

```text
cave_2
market_2
mountain_1
shaman_2
sleeping_1
```

The test set should not be used for training or model selection.

---

# 37. If You Want to Run Only One Severity

For debugging, it is better to process a single severity first rather than the complete dataset.

For example:

```bash
python -m darkflow.pipeline.generate_searaft \
    --split train \
    --severity S4
```

Then:

```bash
python -m darkflow.pipeline.prepare_targets \
    --split train \
    --severity S4
```

Then:

```bash
python -m darkflow.pipeline.generate_features \
    --split train \
    --severity S4
```

Then validate:

```bash
python -m darkflow.training.validate_data \
    --split train \
    --severity S4 \
    --max-samples 20
```

This is useful for checking the complete preprocessing chain before processing the entire dataset.

---

# 38. What Each Important File Does

## Dataset

```text
darkflow/datasets/darkness_dataset.py
```

Responsible for:

- Discovering dataset samples
- Reading image pairs
- Reading `.flo` ground truth
- Applying the configured scene split
- Providing samples to preprocessing/training code

---

## Configuration

```text
darkflow/configs/darkflow.yaml
```

Controls:

- Dataset location
- Dataset severities
- Scene splits
- Image dimensions
- SEA-RAFT checkpoint
- Device
- Observability sigma
- Feature settings
- Output directories

---

## SEA-RAFT Wrapper

```text
models/infer_sea_raft.py
```

Connects the project pipeline to the existing SEA-RAFT implementation.

---

## SEA-RAFT Pipeline

```text
darkflow/pipeline/generate_searaft.py
```

Runs SEA-RAFT over the configured dataset and caches the predicted flow.

---

## Flow Utilities

```text
darkflow/utils/flow_io.py
```

Provides:

- Flow loading
- Flow saving
- Flow error calculation
- Observability calculation

---

## Gradient

```text
darkflow/features/gradient.py
```

Generates the gradient feature from the image pair.

---

## Localised Norm

```text
darkflow/features/localised_norm.py
```

Generates the local temporal image-difference feature.

---

## Observability Target Generation

```text
darkflow/pipeline/prepare_targets.py
```

Creates:

```text
M_obs_GT
```

from:

```text
F_sea
F_gt
```

---

## Feature Generation

```text
darkflow/pipeline/generate_features.py
```

Creates and caches:

```text
Gradient
Localised Norm
```

---

## Observability Network

```text
darkflow/models/observability_net.py
```

Predicts:

```text
M_obs_pred
```

---

## Flow Refinement Network

```text
darkflow/models/flow_refinement_net.py
```

Predicts:

```text
F_pred
```

from the five-channel input.

---

## Training Dataset

```text
darkflow/training/dataset.py
```

Loads all cached components required during training.

---

## Losses

```text
darkflow/training/losses.py
```

Contains:

```text
FlowLoss
ObservabilityLoss
JointLoss
```

---

## Training

```text
darkflow/training/train.py
```

Runs the complete neural-network training loop.

---

## Data Validation

```text
darkflow/training/validate_data.py
```

Checks whether preprocessing produced valid training samples.

---

# 39. Expected Data Dependencies

Each training sample ultimately needs:

```text
Original Dataset
│
├── frame_01.png
├── frame_02.png
└── flow_gt.flo
        │
        ├───────────────┐
        ▼               ▼
    SEA-RAFT         Ground Truth
        │               │
        ▼               │
      F_sea             │
        │               │
        └──────┬────────┘
               ▼
          M_obs_GT
               
Original Images
       │
       ├── Gradient
       │
       └── Localised Norm
```

Therefore, before training, every configured sample should have:

```text
✓ Original images
✓ Ground-truth flow
✓ SEA-RAFT prediction
✓ M_obs_GT
✓ Gradient
✓ Localised Norm
```

---

# 40. Do Not Modify These Things Without Checking

Before changing the pipeline, be careful with:

### Dataset split

Do not randomly change train/validation/test scenes.

### Tensor shapes

Expected model shapes are:

```text
F_sea          [B, 2, H, W]
Gradient       [B, 1, H, W]
Localised Norm [B, 1, H, W]
M_obs_pred     [B, 1, H, W]
F_pred         [B, 2, H, W]
```

### Ground-truth leakage

Do not pass:

```text
F_gt
M_obs_GT
```

into the model input.

### Cached data layout

The preprocessing and training dataset expect the configured output directory structure.

If changing output locations, update:

```text
darkflow/configs/darkflow.yaml
```

and the corresponding dataset code.

---

# 41. Debugging Strategy

If the complete pipeline fails, do not immediately run everything again.

Debug one stage at a time:

```text
Dataset
   │
   ▼
SEA-RAFT
   │
   ▼
M_obs_GT
   │
   ▼
Features
   │
   ▼
Validation
   │
   ▼
Training
```

For example, if training fails:

1. Check that SEA-RAFT `.npy` files exist.
2. Check that `M_obs_gt` files exist.
3. Check that Gradient files exist.
4. Check that Localised Norm files exist.
5. Run `validate_data.py`.
6. Only then debug the training script.

---

# 42. Recommended First Run on a New GPU Machine

Do **not** immediately process the entire dataset.

First verify the environment:

```bash
python --version
python -c "import torch; print(torch.cuda.is_available())"
```

Then verify the code:

```bash
python -m compileall -q darkflow models third_party/SEA-RAFT
```

Then configure one severity:

```text
S4
```

Run SEA-RAFT on a small subset.

Check that `.npy` files are being generated.

Then generate:

```text
M_obs_GT
Gradient
Localised Norm
```

Run:

```bash
python -m darkflow.training.validate_data \
    --split train \
    --severity S4 \
    --max-samples 20
```

Only after this succeeds should you process the complete dataset.

---

# 43. What Should Be Present Before Training?

Before running:

```bash
python -m darkflow.training.train
```

the following should exist:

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

And the configured dataset should still be available at the path specified in:

```text
darkflow/configs/darkflow.yaml
```

---

# 44. Current Implementation Status

The following components are implemented:

```text
✓ Dataset loader
✓ Scene-level dataset split
✓ .flo flow reader
✓ SEA-RAFT integration
✓ SEA-RAFT prediction generation
✓ M_obs_GT generation
✓ Gradient generation
✓ Localised Norm generation
✓ Cached-data validation
✓ Observability Network
✓ Flow Refinement Network
✓ Flow loss
✓ Observability loss
✓ Joint loss
✓ Training dataset
✓ Training loop
✓ Configuration system
✓ Leakage-safe model architecture
```

The complete forward/backward training path has also been tested using synthetic tensors.

---

# 45. Important Research Status

The code pipeline is implemented and locally tested.

However, the **actual research experiment is not considered complete yet**.

The remaining experimental work is:

```text
Real Darkness Dataset
        │
        ▼
Run SEA-RAFT
        │
        ▼
Generate M_obs_GT + Features
        │
        ▼
Validate Real Cached Data
        │
        ▼
Train on Real Data
        │
        ▼
Tune / Validate
        │
        ▼
Held-out Test Evaluation
        │
        ▼
Compare Against SEA-RAFT
        │
        ▼
Ablation Experiments
```

The results of these experiments must be obtained on the actual dataset before drawing research conclusions.

---

# 46. Important Note About Localised Norm

The current Localised Norm implementation is a **provisional implementation** of the feature.

Its code is isolated in:

```text
darkflow/features/localised_norm.py
```

If the final research definition changes, this file can be modified without redesigning the rest of the pipeline.

Do not assume that the current Localised Norm formulation is the final research contribution.

---

# 47. Git / Data Policy

The following should remain outside Git:

```text
Darkness dataset
results/
training/
large generated files
temporary files
virtual environment
```

The `.gitignore` already excludes:

```text
__pycache__/
*.py[cod]
venv/
.venv/
.DS_Store
results/
training/
checkpoints/
.vscode/
.idea/
*.tmp
*.log
```

Therefore, do not force-add ignored large files unless there is a specific reason.

---

# 48. Quick Command Reference

### Activate environment

```bash
source venv/bin/activate
```

### Check GPU

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Compile code

```bash
python -m compileall -q darkflow models third_party/SEA-RAFT
```

### Generate SEA-RAFT

```bash
python -m darkflow.pipeline.generate_searaft --split all
```

### Generate observability targets

```bash
python -m darkflow.pipeline.prepare_targets --split all
```

### Generate features

```bash
python -m darkflow.pipeline.generate_features --split all
```

### Validate data

```bash
python -m darkflow.training.validate_data --split train --max-samples 50
```

### Train

```bash
python -m darkflow.training.train
```

---

# 49. Final Checklist

Before considering the pipeline ready for experiments:

```text
[ ] Repository cloned
[ ] Full-Pipeline branch checked out
[ ] Python environment created
[ ] Dependencies installed
[ ] CUDA available
[ ] Darkness dataset copied to GPU machine
[ ] Dataset path updated in darkflow.yaml
[ ] Dataset structure verified
[ ] SEA-RAFT checkpoint available
[ ] SEA-RAFT device set to CUDA
[ ] Code compilation successful
[ ] SEA-RAFT predictions generated
[ ] M_obs_GT generated
[ ] Gradient generated
[ ] Localised Norm generated
[ ] Cached-data validation successful
[ ] Training started successfully
[ ] Validation performed
[ ] Test evaluation performed
[ ] SEA-RAFT baseline compared against DarkFlow-X
[ ] Ablation experiments performed
```

---

# 50. The One-Line Version

If everything is configured correctly, the project follows this sequence:

```text
PUT DATASET
    ↓
CONFIGURE darkflow.yaml
    ↓
GENERATE SEA-RAFT FLOW
    ↓
GENERATE M_obs_GT
    ↓
GENERATE GRADIENT + LOCALISED NORM
    ↓
VALIDATE DATA
    ↓
TRAIN
    ↓
VALIDATE
    ↓
TEST
    ↓
COMPARE WITH SEA-RAFT
    ↓
ABLATIONS
```

That is the complete DarkFlow-X pipeline.
