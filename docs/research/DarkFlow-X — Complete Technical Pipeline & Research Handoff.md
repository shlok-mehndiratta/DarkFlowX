# DarkFlow-X
## Complete Technical Pipeline, Code Architecture, Research Motivation, and Implementation Handoff

**Project:** DarkFlow-X: Optical Flow Under Extreme Low Light and Glare  
**Repository:** `DarkFlowX`  
**Branch:** `Full-Pipeline`  
**Purpose of this document:** Complete technical handoff for another LLM/developer/researcher

---

# 1. Project Overview

DarkFlow-X is a research project focused on **optical flow estimation under extreme illumination conditions**, particularly:

- very low light,
- severe darkness,
- glare,
- saturation,
- degraded image contrast,
- regions where conventional photometric information becomes unreliable.

The central problem is that conventional optical-flow methods rely heavily on some form of **brightness/appearance consistency** between two consecutive frames.

Under normal illumination, if a pixel moves from one location to another, its appearance is expected to remain reasonably similar.

Under extreme illumination, this assumption can fail.

For example:

- a dark region may contain almost no useful visual information;
- glare can saturate pixels;
- exposure changes can alter intensities;
- shadows and illumination changes can create artificial differences;
- low-texture regions provide weak correspondence evidence.

Therefore, an optical-flow model may produce a flow vector even when the image evidence is insufficient to support that prediction.

DarkFlow-X is designed around the idea of explicitly modeling this problem through **observability**.

Instead of simply asking:

> "What is the optical flow?"

the system additionally asks:

> "Which parts of the image contain enough reliable visual evidence to estimate optical flow?"

This leads to a two-part learning system:

1. an **Observability Network** that predicts where optical-flow estimation is reliable;
2. a **Flow Refinement Network** that uses the predicted observability information to correct a baseline optical-flow prediction.

The baseline optical flow is provided by **SEA-RAFT**.

---

# 2. Core Research Motivation

## 2.1 Problem with conventional optical flow

Optical flow estimates a 2D motion vector for every pixel:

\[
F(x,y) =
\begin{bmatrix}
u(x,y)\\
v(x,y)
\end{bmatrix}
\]

where:

- \(u\) = horizontal motion,
- \(v\) = vertical motion.

Most optical-flow approaches depend on image correspondence.

A simplified brightness-constancy assumption is:

\[
I_1(x,y) \approx I_2(x+u,y+v)
\]

This assumption becomes unreliable under severe illumination degradation.

---

## 2.2 Extreme low-light failure

In a very dark region:

\[
\nabla I \approx 0
\]

The image contains little spatial information.

Multiple possible correspondences may produce almost identical pixel intensities.

Therefore, the optical flow becomes poorly constrained.

---

## 2.3 Glare and saturation

The opposite problem can occur with glare.

Pixels may become saturated:

\[
I(x,y) \rightarrow I_{\max}
\]

Once a large region is saturated, intensity differences no longer accurately describe the underlying scene structure.

Again, optical-flow correspondence becomes unreliable.

---

# 3. Central Idea of DarkFlow-X

The project introduces an intermediate concept:

## Observability

For every pixel, estimate how trustworthy the available visual evidence is for optical-flow estimation.

The system therefore contains two related predictions:

\[
M_{obs}(x,y)
\]

and

\[
F_{pred}(x,y)
\]

where:

- \(M_{obs}\) = observability/confidence of motion evidence;
- \(F_{pred}\) = corrected optical flow.

The system first obtains a baseline flow from SEA-RAFT.

Then it computes image-derived features.

These features are used by an auxiliary network to estimate observability.

The predicted observability is then supplied to the main flow-refinement network.

---

# 4. Overall Architecture

The complete conceptual pipeline is:

```text
                  Two Consecutive Images
                         │
                         │
              ┌──────────┴──────────┐
              │                     │
              ▼                     ▼
         SEA-RAFT                Image Features
              │                     │
              │              ┌──────┴──────┐
              │              │             │
              │          Gradient     Localised Norm
              │              │             │
              │              └──────┬──────┘
              │                     │
              │                     ▼
              │            Observability Net
              │                     │
              │                     ▼
              │               M_obs_pred
              │                     │
              └──────────────┬──────┘
                             │
                             ▼
                  Flow Refinement Network
                             │
                             ▼
                         F_pred
                             │
                             ▼
                    Compare against F_gt
```

During training, ground-truth optical flow is also used to construct the observability target:

```text
SEA-RAFT Flow ───────────────┐
                             │
Ground Truth Flow ───────────┤
                             ▼
                        Per-pixel EPE
                             │
                             ▼
                       M_obs_GT
                             │
                             ▼
                 Observability Loss
```

The important distinction is:

> Ground-truth flow and M_obs_GT are training targets, not inputs to the prediction network.

This is essential to avoid target leakage.

---

# 5. Research Data Flow

For every dataset sample:

```text
frame_01.png
frame_02.png
flow_gt.flo
      │
      ├──────────────► SEA-RAFT
      │                    │
      │                    ▼
      │                F_sea.npy
      │
      ├──────────────► Feature Extraction
      │                    │
      │                    ├── gradient.npy
      │                    └── localised_norm.npy
      │
      │
      └──────────────► Ground Truth
                           │
                           ▼
                      flow_gt.flo

F_sea + F_gt
      │
      ▼
Per-pixel EPE
      │
      ▼
M_obs_GT
```

Then during training:

```text
F_sea
Gradient
Localised Norm
      │
      ▼
ObservabilityNet
      │
      ▼
M_obs_pred
      │
      ▼
┌────────────────────────────────────┐
│ F_sea                              │
│ Gradient                           │
│ Localised Norm                     │
│ M_obs_pred                         │
└────────────────────────────────────┘
      │
      ▼
FlowRefinementNet
      │
      ▼
F_pred
```

Losses compare:

```text
M_obs_pred ─────────► M_obs_GT
F_pred      ─────────► F_gt
```

---

# 6. Dataset

## 6.1 Dataset structure

The expected Darkness dataset is organised into five severity levels:

```text
darkness/
├── S0/
├── S1/
├── S2/
├── S3/
└── S4/
```

Each severity contains scene/pair directories.

Each pair contains:

```text
frame_01.png
frame_02.png
flow_gt.flo
```

Expected image resolution:

```text
Height = 436
Width  = 1024
```

There are:

```text
1041 frame pairs per severity
5 severity levels
```

Total:

```text
5205 frame pairs
```

---

# 7. Severity Levels

The dataset is designed to represent different levels of illumination degradation.

The pipeline treats severity as a first-class dimension:

```text
S0
S1
S2
S3
S4
```

This allows the final evaluation to answer not only:

> "Does DarkFlow-X work?"

but also:

> "How does performance degrade as illumination becomes increasingly difficult?"

---

# 8. Scene-Level Dataset Split

The split is performed at the **scene level**, rather than randomly splitting image pairs.

## Training scenes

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

## Validation scenes

```text
alley_2
ambush_4
bamboo_1
```

## Test scenes

```text
cave_2
market_2
mountain_1
shaman_2
sleeping_1
```

All severity levels are used within each split.

---

# 9. Why Scene-Level Splitting?

Randomly splitting individual image pairs can cause severe data leakage.

Consecutive frames from the same scene are visually highly correlated.

If frame pair A from a scene is used for training and another nearby pair from the same scene is used for testing, the model may effectively see the same environment during training and evaluation.

Scene-level splitting avoids this.

The intended evaluation therefore becomes:

```text
Training scenes
       │
       ▼
Learn correction behaviour
       │
       ▼
Unseen validation scenes
       │
       ▼
Tune / monitor
       │
       ▼
Completely unseen test scenes
```

This provides a stronger test of generalisation.

---

# 10. Repository Structure

The important project structure is:

```text
DarkFlow-X/
│
├── checkpoints/
│   └── sea_raft_spring_M/
│       └── model.safetensors
│
├── models/
│   ├── infer_sea_raft.py
│   ├── run_searaft_sintel.py
│   └── evaluate_pairs.py
│
├── third_party/
│   └── SEA-RAFT/
│
├── darkflow/
│   ├── __init__.py
│   │
│   ├── configs/
│   │   ├── __init__.py
│   │   └── darkflow.yaml
│   │
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── darkness_dataset.py
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   ├── gradient.py
│   │   └── localised_norm.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── observability_net.py
│   │   └── flow_refinement_net.py
│   │
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── generate_searaft.py
│   │   ├── prepare_targets.py
│   │   └── generate_features.py
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── losses.py
│   │   ├── train.py
│   │   └── validate_data.py
│   │
│   └── utils/
│       ├── __init__.py
│       └── flow_io.py
│
├── results/
│   └── darkflow/
│
└── venv/
```

---

# 11. Configuration

The central configuration file is:

```text
darkflow/configs/darkflow.yaml
```

Current configuration:

```yaml
dataset:
  root: "PATH/TO/darkness"
  severities:
    - S0
    - S1
    - S2
    - S3
    - S4
  image_height: 436
  image_width: 1024

splits:
  train:
    - alley_1
    - ambush_2
    - ambush_5
    - ambush_6
    - ambush_7
    - bamboo_2
    - bandage_1
    - bandage_2
    - cave_4
    - market_5
    - market_6
    - shaman_3
    - sleeping_2
    - temple_2
    - temple_3

  val:
    - alley_2
    - ambush_4
    - bamboo_1

  test:
    - cave_2
    - market_2
    - mountain_1
    - shaman_2
    - sleeping_1

searaft:
  checkpoint:
    "checkpoints/sea_raft_spring_M/model.safetensors"
  device: "mps"
  iterations: 12

observability:
  sigma: 1.0

features:
  gradient:
    enabled: true

  localised_norm:
    enabled: true
    kernel_size: 7

outputs:
  root: "results/darkflow"

  searaft:
    "results/darkflow/searaft"

  observability_gt:
    "results/darkflow/targets/M_obs_gt"

  features:
    "results/darkflow/features"
```

---

# 12. Important Configuration Change on GPU Machine

The current config contains:

```yaml
dataset:
  root: "PATH/TO/darkness"
```

This is intentionally a placeholder.

The machine that actually contains the Darkness dataset must change this to the real dataset path.

For example:

```yaml
dataset:
  root: "/absolute/path/to/darkness"
```

On a CUDA GPU machine, the device should normally be changed from:

```yaml
device: "mps"
```

to:

```yaml
device: "cuda"
```

The checkpoint path must also exist relative to the project root or be changed to an absolute path.

---

# 13. Why the Pipeline Is Split Into Stages

The pipeline deliberately separates expensive preprocessing from training.

Instead of running SEA-RAFT every time a training sample is loaded:

```text
Training
   │
   ├── Run SEA-RAFT
   ├── Calculate features
   ├── Calculate target
   └── Train
```

we preprocess once:

```text
Dataset
   │
   ├── SEA-RAFT inference ─────► cached F_sea
   │
   ├── Ground truth ───────────► cached M_obs_GT
   │
   └── Feature extraction ─────► cached features
                                      │
                                      ▼
                                  Training
```

This provides:

- reproducibility,
- faster training,
- easier debugging,
- separation of preprocessing errors from model errors,
- deterministic cached inputs.

---

# 14. Stage 1 — SEA-RAFT Inference

File:

```text
darkflow/pipeline/generate_searaft.py
```

## Purpose

Run the existing SEA-RAFT implementation over every configured dataset pair.

SEA-RAFT is treated as the baseline optical-flow estimator.

DarkFlow-X does **not** replace SEA-RAFT.

Instead:

```text
SEA-RAFT
    │
    ▼
Baseline flow
    │
    ▼
DarkFlow-X correction
```

This is important because DarkFlow-X is intended to learn how to improve a strong existing optical-flow prediction under difficult illumination.

---

# 15. Existing SEA-RAFT Integration

The project already contains:

```text
models/infer_sea_raft.py
```

This provides:

```python
run_inference(
    img1_path,
    img2_path,
    device=None,
    checkpoint=None
)
```

It returns:

```python
{
    "flow": ...,
    "uncertainty": ...
}
```

The returned flow is internally represented as:

```text
[2, H, W]
```

where the two channels represent:

```text
u
v
```

DarkFlow-X converts this to:

```text
[H, W, 2]
```

before saving.

---

# 16. SEA-RAFT Output

The generated cache follows:

```text
results/darkflow/searaft/
    train/
        S0/
            scene/
                pair.npy
        S1/
        ...
    val/
    test/
```

Each `.npy` contains:

```text
[H, W, 2]
```

The file represents:

\[
F_{SEA}
\]

---

# 17. Why Cache SEA-RAFT?

SEA-RAFT inference is significantly more expensive than loading a NumPy file.

Without caching, every training epoch would repeatedly run SEA-RAFT.

That would make training unnecessarily slow.

Caching gives:

```text
SEA-RAFT once
        ↓
F_sea.npy
        ↓
many training epochs
```

rather than:

```text
epoch 1 → SEA-RAFT
epoch 2 → SEA-RAFT
epoch 3 → SEA-RAFT
...
```

---

# 18. Stage 2 — Constructing M_obs_GT

File:

```text
darkflow/pipeline/prepare_targets.py
```

This stage creates the supervision target for the auxiliary observability network.

The central idea is:

> If SEA-RAFT is close to ground truth, the region is considered observable/reliable.

---

# 19. Per-Pixel Flow Error

For every pixel:

\[
E(x,y)
=
\left\|
F_{SEA}(x,y)-F_{GT}(x,y)
\right\|_2
\]

where:

\[
F_{SEA} =
\begin{bmatrix}
u_{SEA}\\
v_{SEA}
\end{bmatrix}
\]

and:

\[
F_{GT} =
\begin{bmatrix}
u_{GT}\\
v_{GT}
\end{bmatrix}
\]

Therefore:

\[
E(x,y)
=
\sqrt{
(u_{SEA}-u_{GT})^2+
(v_{SEA}-v_{GT})^2
}
\]

This is the standard per-pixel endpoint error.

---

# 20. Converting Error Into Observability

The project converts error into a continuous observability target:

\[
M_{obs}^{GT}
=
\exp
\left(
-\frac{E^2}{2\sigma^2}
\right)
\]

Current configuration:

\[
\sigma=1.0
\]

Therefore:

- low flow error → observability near 1;
- high flow error → observability near 0.

This produces a smooth target rather than a hard binary mask.

---

# 21. Why Continuous Observability?

A binary target such as:

```text
E < threshold → 1
E >= threshold → 0
```

throws away information.

For example:

```text
E = 0.1 → very reliable
E = 0.8 → mostly reliable
E = 1.5 → uncertain
E = 10  → highly unreliable
```

A continuous mapping preserves this gradual distinction.

The Gaussian-style mapping is therefore useful as an initial formulation.

---

# 22. M_obs_GT Output

The target is saved as:

```text
results/darkflow/targets/M_obs_gt/
    train/
        S0/
            scene/
                pair.npy
```

Each target has shape:

```text
[H, W]
```

with expected values:

```text
0 <= M_obs_GT <= 1
```

---

# 23. Target Leakage Rule

This is one of the most important design constraints.

The following is allowed during training:

```text
F_sea
Gradient
Localised Norm
        │
        ▼
   M_obs_pred
```

and:

```text
M_obs_pred
        │
        ▼
FlowRefinementNet
```

But the following is **not allowed**:

```text
M_obs_GT ──► FlowRefinementNet
```

because M_obs_GT is calculated directly from:

```text
F_sea + F_gt
```

and therefore contains information derived from the ground-truth flow.

Similarly:

```text
F_gt ──► model input
```

is forbidden.

Ground truth exists only for supervision.

---

# 24. Stage 3 — Feature Generation

File:

```text
darkflow/pipeline/generate_features.py
```

Two image-derived features are currently generated:

1. Gradient
2. Localised Norm

These features attempt to describe the local visual evidence available for motion estimation.

---

# 25. Feature 1 — Gradient

File:

```text
darkflow/features/gradient.py
```

The image is converted to grayscale using approximately:

\[
I_{gray}
=
0.299R+
0.587G+
0.114B
\]

Then Sobel gradients are calculated.

Conceptually:

\[
G_x = S_x * I
\]

\[
G_y = S_y * I
\]

The gradient magnitude is:

\[
G =
\sqrt{G_x^2+G_y^2}
\]

This gives a measure of local spatial structure.

---

# 26. Why Gradient?

Optical-flow estimation benefits from spatial structure.

A flat region such as:

```text
████████████
████████████
████████████
```

provides weak positional evidence.

An edge or textured boundary provides stronger information.

Therefore gradient magnitude can serve as an image-derived indicator of local structure.

However, gradient alone is insufficient.

A bright saturated edge, for example, may have strong gradient while still being problematic for optical-flow estimation.

This motivates combining multiple features.

---

# 27. Feature 2 — Localised Norm

File:

```text
darkflow/features/localised_norm.py
```

The current implementation computes a local temporal difference magnitude.

Given two images:

\[
D(x,y)=I_2(x,y)-I_1(x,y)
\]

The squared difference is locally averaged.

For a neighbourhood \(\mathcal{N}\):

\[
N_{local}(x,y)
=
\sqrt{
\operatorname{mean}_{(i,j)\in\mathcal{N}}
\left[
(I_2-I_1)^2
\right]
}
\]

The current implementation uses:

```text
kernel_size = 7
```

and averages over RGB channels.

---

# 28. Important Note About Localised Norm

The exact research definition of Localised Norm is **still provisional**.

The implementation currently provides a clean, isolated feature module so that the definition can easily be replaced later.

This is intentional.

The rest of the pipeline should not need to change if the final research definition becomes:

```text
different local norm
```

or:

```text
different temporal feature
```

or another image-derived local evidence measure.

The important architectural contract is:

```text
image pair
   │
   ▼
localised norm
   │
   ▼
single-channel feature
```

---

# 29. Feature Outputs

The features are saved under:

```text
results/darkflow/features/
```

with:

```text
gradient/<pair>.npy
localised_norm/<pair>.npy
```

Each feature is:

```text
[H, W]
```

---

# 30. Complete Preprocessing Pipeline

At this point the raw dataset has been converted into reusable cached information:

```text
Raw Dataset
│
├── frame_01.png
├── frame_02.png
└── flow_gt.flo
        │
        ├──────────────────────┐
        │                      │
        ▼                      ▼
    SEA-RAFT             Feature Extraction
        │                      │
        ▼                      ├── Gradient
    F_sea.npy                  └── Localised Norm
        │
        ▼
Compare with F_gt
        │
        ▼
M_obs_GT.npy
```

---

# 31. Stage 4 — Training Dataset

File:

```text
darkflow/training/dataset.py
```

The training dataset class is:

```python
DarkFlowTrainingDataset
```

Its job is to combine the independently generated caches into one training sample.

---

# 32. Training Sample

For every sample, the dataset returns:

```python
{
    "f_sea": ...,
    "gradient": ...,
    "localised_norm": ...,
    "m_obs_gt": ...,
    "flow_gt": ...,
    "severity": ...,
    "scene": ...,
    "pair": ...
}
```

Tensor shapes are:

```text
f_sea          → [2, H, W]
gradient       → [1, H, W]
localised_norm → [1, H, W]
m_obs_gt       → [1, H, W]
flow_gt        → [2, H, W]
```

---

# 33. Why the Dataset Does Not Return M_obs_pred

`M_obs_pred` is not a stored ground-truth quantity.

It is produced by the neural network:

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

Therefore the dataset correctly provides:

```text
M_obs_GT
```

but not:

```text
M_obs_pred
```

This prevents accidentally confusing the prediction with the supervision target.

---

# 34. Dataset Validation

File:

```text
darkflow/training/validate_data.py
```

This script verifies the real cached dataset before training.

It checks:

### SEA-RAFT flow

```text
shape = [2, 436, 1024]
```

### Gradient

```text
shape = [1, 436, 1024]
gradient >= 0
```

### Localised Norm

```text
shape = [1, 436, 1024]
localised_norm >= 0
```

### M_obs_GT

```text
shape = [1, 436, 1024]
0 <= M_obs_GT <= 1
```

### Ground truth flow

```text
shape = [2, 436, 1024]
```

It also checks finite values.

---

# 35. Validation Commands

Train:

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

Specific severity:

```bash
python -m darkflow.training.validate_data \
    --split train \
    --severity S4 \
    --max-samples 50
```

---

# 36. Observability Network

File:

```text
darkflow/models/observability_net.py
```

The Observability Network receives:

```text
Gradient
Localised Norm
```

Therefore:

```text
Input channels = 2
```

Input:

```text
[B, 2, H, W]
```

Output:

```text
[B, 1, H, W]
```

The output is passed through a sigmoid.

Therefore:

\[
0 \le M_{obs}^{pred} \le 1
\]

---

# 37. Why the Observability Network Is Separate

Observability is conceptually different from flow.

The model should first learn:

> Where is the available visual evidence trustworthy?

rather than directly trying to make a flow prediction.

This creates an interpretable intermediate representation:

```text
Image evidence
      │
      ▼
Observability
      │
      ▼
Flow correction
```

It also allows observability to be evaluated independently.

---

# 38. Flow Refinement Network

File:

```text
darkflow/models/flow_refinement_net.py
```

The main network receives five channels.

They are:

```text
2 channels → F_sea
1 channel  → Gradient
1 channel  → Localised Norm
1 channel  → M_obs_pred
```

Total:

```text
5 channels
```

Therefore:

```text
Input:
[B, 5, H, W]

Output:
[B, 2, H, W]
```

The two output channels represent:

```text
u_pred
v_pred
```

---

# 39. Why Feed F_sea to the Refinement Network?

The objective is not to learn optical flow completely from scratch.

SEA-RAFT already provides a strong baseline.

DarkFlow-X instead learns:

\[
F_{pred}
=
f(
F_{SEA},
G,
N_{local},
M_{obs}^{pred}
)
\]

The network therefore learns a correction strategy.

Conceptually:

```text
SEA-RAFT:
"Here is my best flow estimate."

DarkFlow-X:
"I know where that estimate is reliable and where the image evidence is weak.
I will use that information to refine the estimate."
```

This reduces the learning burden compared with predicting optical flow from raw images alone.

---

# 40. Why Use M_obs_pred Instead of M_obs_GT?

During training it might be tempting to provide:

```text
M_obs_GT
```

to the flow network.

That would be problematic.

At inference time, M_obs_GT cannot be calculated because it requires:

```text
F_gt
```

which is unavailable.

Therefore the real inference pipeline must be:

```text
images
   │
   ▼
SEA-RAFT
   │
   ▼
F_sea
   │
   ├──► features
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
```

The training pipeline uses exactly the same dependency structure.

---

# 41. Loss Functions

File:

```text
darkflow/training/losses.py
```

There are three components:

1. FlowLoss
2. ObservabilityLoss
3. JointLoss

---

# 42. Flow Loss

The flow loss is the mean per-pixel endpoint error.

For prediction:

\[
F_{pred}
\]

and ground truth:

\[
F_{GT}
\]

the loss is:

\[
L_{flow}
=
\operatorname{mean}
\left(
\|F_{pred}-F_{GT}\|_2
\right)
\]

This directly optimizes the desired optical-flow accuracy.

---

# 43. Observability Loss

The observability target is continuous:

\[
M_{obs}^{GT}\in[0,1]
\]

The predicted observability is:

\[
M_{obs}^{pred}\in[0,1]
\]

The current implementation uses mean squared error:

\[
L_{obs}
=
\operatorname{MSE}
(
M_{obs}^{pred},
M_{obs}^{GT}
)
\]

---

# 44. Joint Loss

The complete objective is:

\[
L_{total}
=
\lambda_{obs}L_{obs}
+
\lambda_{flow}L_{flow}
\]

Current implementation defaults to:

```text
lambda_obs  = 1.0
lambda_flow = 1.0
```

These weights should be treated as hyperparameters rather than permanent research conclusions.

---

# 45. Why Joint Training?

If only the flow network is trained:

```text
F_sea
   │
   ▼
FlowRefinementNet
```

the model may learn to exploit image features without explicitly learning observability.

If only the observability network is trained, there is no direct flow improvement.

Joint training creates the intended relationship:

```text
Image Evidence
      │
      ▼
Observability
      │
      ▼
Flow Refinement
```

The auxiliary objective therefore gives the model an additional learning signal.

---

# 46. Training Pipeline

File:

```text
darkflow/training/train.py
```

The trainer performs:

```text
Load batch
    │
    ├── F_sea
    ├── Gradient
    ├── Localised Norm
    ├── M_obs_GT
    └── F_gt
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
JointLoss
    │
    ▼
Backward
    │
    ▼
AdamW
    │
    ▼
Parameter update
```

---

# 47. Training Data Flow in Detail

The batch contains:

```text
F_sea
Gradient
Localised Norm
M_obs_GT
F_gt
```

First:

```python
m_obs_pred = obs_net(
    torch.cat(
        [gradient, localised_norm],
        dim=1
    )
)
```

Then:

```python
f_pred = flow_net(
    f_sea,
    gradient,
    localised_norm,
    m_obs_pred
)
```

Finally:

```python
losses = criterion(
    flow_pred=f_pred,
    flow_gt=flow_gt,
    m_obs_pred=m_obs_pred,
    m_obs_gt=m_obs_gt
)
```

The total loss is backpropagated.

---

# 48. Optimizer

The training implementation uses:

```text
AdamW
```

This is appropriate as a strong initial optimizer for the CNN-based architecture.

The exact:

- learning rate,
- weight decay,
- number of epochs,
- scheduler,
- batch size,

should be treated as training configuration/hyperparameters rather than hard-coded research assumptions.

---

# 49. Model Integration Test

Before real training, the complete architecture was tested using synthetic tensors.

The test verified:

```text
F_sea:
(2, 2, 436, 1024)

M_obs_pred:
(2, 1, 436, 1024)

F_pred:
(2, 2, 436, 1024)
```

The complete forward + loss pipeline successfully produced:

```text
L_obs   = 0.0861426
L_flow  = 1.2694652
L_total = 1.3125365
```

Most importantly, gradient tracking was confirmed.

---

# 50. Backward Pass Validation

A trainer smoke test also successfully verified:

```text
Forward pass
      ↓
Joint loss
      ↓
Backward pass
      ↓
AdamW optimizer
      ↓
Parameter update
```

Observed smoke-test values included:

```text
L_obs   = 0.085921
L_flow  = 1.274210
L_total = 1.360131
```

This confirms that the architecture is not merely syntactically valid; the complete computational graph is differentiable and trainable.

---

# 51. Shape Contract

The most important tensor-shape contract is:

```text
Image 1
    [3, H, W]

Image 2
    [3, H, W]

SEA-RAFT flow
    [2, H, W]

Gradient
    [1, H, W]

Localised Norm
    [1, H, W]

M_obs_GT
    [1, H, W]

M_obs_pred
    [1, H, W]

F_pred
    [2, H, W]

F_gt
    [2, H, W]
```

After batching:

```text
[B, C, H, W]
```

---

# 52. Ground Truth Flow Format

The dataset stores optical flow as `.flo`.

The utility:

```text
darkflow/utils/flow_io.py
```

contains:

```python
read_flo()
```

and validates the standard `.flo` magic number:

```text
202021.25
```

The flow is converted to:

```text
[H, W, 2]
```

before being converted to PyTorch:

```text
[2, H, W]
```

---

# 53. Utility Module

File:

```text
darkflow/utils/flow_io.py
```

Important functions include:

### save_flow_npy

Stores a flow array as NumPy.

### load_flow_npy

Loads a flow and validates the expected shape.

### flow_error

Computes per-pixel endpoint error.

### observability_from_error

Converts error into:

\[
\exp
\left(
-\frac{E^2}{2\sigma^2}
\right)
\]

This centralises the observability definition so that preprocessing and training use the same mathematical implementation.

---

# 54. Why Centralise Mathematical Operations?

Research code becomes dangerous when the same equation is implemented in multiple files.

For example, if:

```text
prepare_targets.py
```

uses one observability equation while:

```text
training/
```

uses another, the training labels and evaluation logic can silently disagree.

Therefore the mathematical operation is placed in:

```text
darkflow/utils/flow_io.py
```

and reused.

---

# 55. Current End-to-End Pipeline

The complete intended system is:

```text
                 RAW DARKNESS DATASET
                         │
                         ▼
                Dataset Discovery
                         │
              ┌──────────┼──────────┐
              │          │          │
              ▼          ▼          ▼
          frame_01    frame_02    flow_gt
              │          │          │
              └────┬─────┘          │
                   │                │
                   ▼                │
                SEA-RAFT            │
                   │                │
                   ▼                │
                 F_sea               │
                   │                │
                   │                ▼
                   │             F_gt
                   │                │
                   └───────┬────────┘
                           ▼
                      EPE Error
                           │
                           ▼
                       M_obs_GT
                           │
                           │
Images ───────────► Feature Extraction
                           │
                    ┌──────┴──────┐
                    ▼             ▼
                Gradient     Localised Norm
                    │             │
                    └──────┬──────┘
                           ▼
                    ObservabilityNet
                           │
                           ▼
                     M_obs_pred
                           │
             ┌─────────────┼─────────────┐
             │             │             │
             ▼             ▼             ▼
           F_sea       Gradient     Localised Norm
             │             │             │
             └─────────────┼─────────────┘
                           │
                           ▼
                    FlowRefinementNet
                           │
                           ▼
                         F_pred
                           │
                    ┌──────┴──────┐
                    ▼             ▼
                 F_gt         M_obs_GT
                    │             │
                    ▼             ▼
                L_flow          L_obs
                    │             │
                    └──────┬──────┘
                           ▼
                         L_total
                           │
                           ▼
                       Backprop
                           │
                           ▼
                      Model Update
```

---

# 56. Inference-Time Pipeline

At inference time, ground truth is unavailable.

Therefore:

```text
frame_01
frame_02
   │
   ▼
SEA-RAFT
   │
   ▼
F_sea
   │
   ├───────────────┐
   │               │
   ▼               ▼
Features      F_sea
   │               │
   ▼               │
ObservabilityNet   │
   │               │
   ▼               │
M_obs_pred         │
   │               │
   └───────┬───────┘
           ▼
   FlowRefinementNet
           │
           ▼
        F_pred
```

No:

```text
F_gt
```

or:

```text
M_obs_GT
```

is needed.

This is why the architecture is implementable at deployment time.

---

# 57. Training-Time vs Inference-Time

## Training

Available:

```text
F_sea
Gradient
Localised Norm
F_gt
M_obs_GT
```

Model generates:

```text
M_obs_pred
F_pred
```

and computes losses.

---

## Inference

Available:

```text
F_sea
Gradient
Localised Norm
```

Model generates:

```text
M_obs_pred
F_pred
```

Ground truth is not required.

---

# 58. Why This Architecture Is Research-Relevant

The project is not simply:

```text
SEA-RAFT + CNN
```

The research idea is the explicit modelling of **motion observability under adverse illumination**.

The conceptual contribution is:

```text
Adverse illumination
        ↓
Visual evidence becomes spatially unreliable
        ↓
Explicitly estimate observability
        ↓
Use observability to guide flow refinement
```

This gives a mechanism for the model to distinguish:

```text
"the baseline flow is wrong"
```

from:

```text
"the image does not contain enough reliable evidence here"
```

---

# 59. Important Research Distinction

Observability should not automatically be interpreted as:

```text
image brightness
```

or:

```text
pixel intensity
```

A region can be bright but unreliable due to saturation.

A region can be dark but still contain useful structure.

Therefore the goal is to learn observability from multiple image-derived cues rather than directly defining:

```text
dark = bad
bright = good
```

---

# 60. Existing SEA-RAFT Code Must Be Preserved

The project already contains a working SEA-RAFT integration:

```text
models/infer_sea_raft.py
```

This should be treated as a stable dependency.

The DarkFlow-X pipeline calls it rather than duplicating SEA-RAFT implementation.

The checkpoint is:

```text
checkpoints/sea_raft_spring_M/model.safetensors
```

The existing SEA-RAFT package is:

```text
third_party/SEA-RAFT/
```

---

# 61. Current Implementation Status

The following parts have been implemented and syntax/import tested.

## Configuration

```text
darkflow/configs/darkflow.yaml
```

Implemented.

---

## Dataset discovery

```text
darkflow/datasets/darkness_dataset.py
```

Implemented.

---

## Gradient

```text
darkflow/features/gradient.py
```

Implemented.

---

## Localised Norm

```text
darkflow/features/localised_norm.py
```

Implemented as the current provisional formulation.

---

## SEA-RAFT generation

```text
darkflow/pipeline/generate_searaft.py
```

Implemented.

---

## Observability target generation

```text
darkflow/pipeline/prepare_targets.py
```

Implemented.

---

## Feature generation

```text
darkflow/pipeline/generate_features.py
```

Implemented.

---

## Observability Network

```text
darkflow/models/observability_net.py
```

Implemented.

---

## Flow Refinement Network

```text
darkflow/models/flow_refinement_net.py
```

Implemented.

---

## Losses

```text
darkflow/training/losses.py
```

Implemented.

---

## Training dataset

```text
darkflow/training/dataset.py
```

Implemented.

---

## Trainer

```text
darkflow/training/train.py
```

Implemented and smoke-tested.

---

## Real-data validator

```text
darkflow/training/validate_data.py
```

Implemented.

---

# 62. Tests Already Passed

Full compilation/import checking was performed.

The project successfully passed:

```bash
python -m compileall -q darkflow models third_party/SEA-RAFT
```

DarkFlow imports passed.

SEA-RAFT integration passed.

Configuration parsing passed.

Model shape tests passed.

Loss tests passed.

Full model forward pass passed.

Full trainer smoke test passed.

---

# 63. Observability Network Shape Test

Synthetic input:

```text
[2, 2, 436, 1024]
```

Output:

```text
[2, 1, 436, 1024]
```

Output range was within:

```text
[0, 1]
```

as expected from sigmoid.

---

# 64. Flow Refinement Network Shape Test

Input:

```text
F_sea:
[2, 2, 436, 1024]

Gradient:
[2, 1, 436, 1024]

Localised Norm:
[2, 1, 436, 1024]

M_obs_pred:
[2, 1, 436, 1024]
```

Output:

```text
F_pred:
[2, 2, 436, 1024]
```

---

# 65. Full Model Integration Test

The complete chain:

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
      │
      +
F_sea
      +
Gradient
      +
Localised Norm
      +
M_obs_pred
      │
      ▼
FlowRefinementNet
      │
      ▼
F_pred
```

was successfully executed using synthetic tensors.

---

# 66. Loss Test

Example test values:

```text
L_flow = 1.4142134
L_obs  = 1.0
```

Joint loss test:

```text
L_total = 1.9142134
```

This confirms the weighting mechanism works.

---

# 67. Full Forward + Loss + Backward Test

The full system successfully produced:

```text
M_obs_pred: [2, 1, 436, 1024]
F_pred:     [2, 2, 436, 1024]

L_obs:      0.0861426
L_flow:     1.2694652
L_total:    1.3125365
```

The backward pass was also successful.

This is an important milestone because it verifies the complete learning graph.

---

# 68. Current Real-Data Status

The actual Darkness dataset is not currently present on the development Mac.

Therefore the following stages have been implemented but have **not yet been validated end-to-end on the complete real dataset**:

```text
SEA-RAFT generation
M_obs_GT generation
Feature generation
Real-data training dataset loading
Real training
Real validation
Real test evaluation
```

These must be executed on the machine containing the actual dataset and appropriate GPU compute.

---

# 69. GPU Machine Setup

The friend/machine running the complete pipeline needs:

```text
Python environment
PyTorch
CUDA-capable GPU
DarkFlow-X repository
Darkness dataset
SEA-RAFT checkpoint
```

The current development environment uses:

```text
Python 3.12.4
```

and:

```text
venv/
```

rather than conda.

---

# 70. Recommended Setup

From repository root:

```bash
source venv/bin/activate
```

Verify:

```bash
python --version
```

Then verify PyTorch:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

On a CUDA machine, the second output should be:

```text
True
```

---

# 71. Configure Dataset

Edit:

```text
darkflow/configs/darkflow.yaml
```

Change:

```yaml
dataset:
  root: "PATH/TO/darkness"
```

to the actual dataset location.

For CUDA:

```yaml
searaft:
  device: "cuda"
```

---

# 72. Recommended Execution Order

Do not start training immediately.

Run the stages sequentially:

```text
1. Configure dataset
        ↓
2. Validate dataset discovery
        ↓
3. Generate SEA-RAFT predictions
        ↓
4. Generate M_obs_GT
        ↓
5. Generate Gradient + Localised Norm
        ↓
6. Validate generated caches
        ↓
7. Run trainer
        ↓
8. Validate on validation scenes
        ↓
9. Tune hyperparameters
        ↓
10. Final test evaluation
```

---

# 73. Stage 1 Command

Run:

```bash
python -m darkflow.pipeline.generate_searaft \
    --split train
```

Then validation:

```bash
python -m darkflow.pipeline.generate_searaft \
    --split val
```

Then test:

```bash
python -m darkflow.pipeline.generate_searaft \
    --split test
```

---

# 74. Severity-Specific Execution

The generator supports severity selection.

For example:

```bash
python -m darkflow.pipeline.generate_searaft \
    --split train \
    --severity S4
```

This is useful for debugging before processing the entire dataset.

---

# 75. Stage 2 Command

After SEA-RAFT predictions exist:

```bash
python -m darkflow.pipeline.prepare_targets \
    --split train
```

Then:

```bash
python -m darkflow.pipeline.prepare_targets \
    --split val
```

and:

```bash
python -m darkflow.pipeline.prepare_targets \
    --split test
```

---

# 76. Stage 3 Command

Generate features:

```bash
python -m darkflow.pipeline.generate_features \
    --split train
```

Then:

```bash
python -m darkflow.pipeline.generate_features \
    --split val
```

and:

```bash
python -m darkflow.pipeline.generate_features \
    --split test
```

The script supports:

```text
--split train
--split val
--split test
--split all
```

and:

```text
--severity S0
...
--severity S4
```

---

# 77. Validate the Prepared Dataset

Before training:

```bash
python -m darkflow.training.validate_data \
    --split train \
    --max-samples 50
```

Then:

```bash
python -m darkflow.training.validate_data \
    --split val \
    --max-samples 50
```

If these fail, **do not start training**.

Fix the data pipeline first.

---

# 78. Training

Once real-data validation passes, run:

```bash
python -m darkflow.training.train
```

The exact training configuration should be confirmed from the current `train.py` before large-scale execution.

The important architecture is already fixed:

```text
ObservabilityNet
        ↓
M_obs_pred
        ↓
FlowRefinementNet
        ↓
F_pred
```

with:

```text
JointLoss
```

providing supervision.

---

# 79. Expected Training Objective

For every batch:

```text
Input:
F_sea
Gradient
Localised Norm
```

Auxiliary network:

```text
M_obs_pred
```

Main network:

```text
F_pred
```

Loss:

```text
L_total
=
λ_obs × MSE(M_obs_pred, M_obs_GT)
+
λ_flow × EPE(F_pred, F_gt)
```

Then:

```text
backpropagation
        ↓
AdamW
        ↓
parameter update
```

---

# 80. Evaluation Strategy

Evaluation should not only report one overall optical-flow score.

The research question is specifically about adverse illumination.

Therefore evaluation should be broken down by:

```text
Severity
Scene
Baseline vs DarkFlow-X
```

At minimum:

```text
SEA-RAFT
vs
DarkFlow-X
```

should be compared.

---

# 81. Severity-Wise Evaluation

The most important experiment is:

```text
S0
S1
S2
S3
S4
```

Compare baseline and proposed method at each severity.

Expected analysis structure:

```text
Severity | SEA-RAFT | DarkFlow-X | Improvement
------------------------------------------------
S0       | ...      | ...        | ...
S1       | ...      | ...        | ...
S2       | ...      | ...        | ...
S3       | ...      | ...        | ...
S4       | ...      | ...        | ...
```

The key question is whether DarkFlow-X provides increasing benefit as illumination becomes more difficult.

---

# 82. Recommended Evaluation Metrics

The project currently identifies:

### Sintel EPE

Lower is better.

\[
EPE =
\frac{1}{N}
\sum_i
\|F_i^{pred}-F_i^{gt}\|_2
\]

### KITTI Fl-all

Lower is better.

### Occlusion EPE

Evaluate error specifically in occluded regions.

### Adverse-severity AUC

Measure performance behaviour across severity levels.

### Calibration Error

Useful for determining whether predicted observability corresponds to actual reliability.

---

# 83. Observability Evaluation

Because DarkFlow-X explicitly predicts observability, this output should also be evaluated independently.

Possible analysis:

```text
M_obs_pred
      │
      ▼
Compare with M_obs_GT
      │
      ▼
MSE / calibration
```

But the strongest analysis should go beyond MSE.

For example, sort pixels by predicted observability:

```text
high observability
        ↓
low observability
```

and verify whether actual flow error increases as predicted observability decreases.

This directly tests whether the observability concept is meaningful.

---

# 84. Important Ablation Experiments

The architecture should eventually be tested through ablations.

## Ablation 1 — SEA-RAFT baseline

```text
F_pred = F_sea
```

No DarkFlow-X correction.

---

## Ablation 2 — Flow refinement without observability

```text
F_sea
+
Gradient
+
Localised Norm
        │
        ▼
FlowRefinementNet
```

No M_obs channel.

This tests whether explicit observability provides value.

---

## Ablation 3 — Full DarkFlow-X

```text
F_sea
+
Gradient
+
Localised Norm
+
M_obs_pred
```

This tests the complete architecture.

---

## Ablation 4 — Feature contribution

Remove Gradient.

Then remove Localised Norm.

This tests whether each feature contributes.

---

# 85. Important Research Question

A key experiment should compare:

```text
SEA-RAFT
```

against:

```text
SEA-RAFT + simple CNN refinement
```

against:

```text
SEA-RAFT + observability-guided refinement
```

This separates the contribution of:

```text
"adding a CNN"
```

from:

```text
"adding explicit observability modelling"
```

The second is the more important research claim.

---

# 86. Potential Future Improvements

Several components are intentionally modular and can be improved later.

## Localised Norm

Current implementation is provisional.

It can be replaced without changing the rest of the architecture.

---

## Observability Target

Current formulation:

\[
M_{obs}^{GT}
=
e^{-E^2/(2\sigma^2)}
\]

The choice of \(\sigma\) should eventually be investigated.

---

## Loss Weighting

Current:

```text
lambda_obs = 1
lambda_flow = 1
```

These may require tuning.

---

## Network Architecture

The current networks are intentionally simple same-resolution CNNs.

They can later be replaced with:

- U-Net-style architecture,
- residual CNN,
- multi-scale architecture,
- attention-based architecture,
- lightweight encoder-decoder.

However, architectural changes should be evaluated against the research hypothesis rather than introduced merely for complexity.

---

# 87. Potential Issue: SEA-RAFT Model Loading Efficiency

The current wrapper:

```text
models/infer_sea_raft.py
```

contains:

```python
run_inference(...)
```

which currently loads the model internally.

Therefore the current preprocessing script may effectively perform:

```text
sample 1 → load model → inference
sample 2 → load model → inference
sample 3 → load model → inference
...
```

This is functionally correct but computationally inefficient.

For large-scale processing, the next optimization should be:

```text
load SEA-RAFT once
        ↓
process all pairs
```

while preserving the existing inference behaviour.

This optimization should be made only after functional correctness has been established.

---

# 88. Why Correctness Comes Before Optimization

The pipeline is currently being developed in stages.

The correct priority is:

```text
Correctness
   ↓
Real-data validation
   ↓
End-to-end execution
   ↓
Performance profiling
   ↓
Optimization
```

It is better to have a slower pipeline that is verified than a fast pipeline with hidden preprocessing errors.

---

# 89. Reproducibility Principles

The pipeline should preserve:

- fixed dataset split,
- fixed severity definitions,
- fixed cached preprocessing,
- fixed random seeds,
- configuration-driven paths,
- explicit checkpoint paths,
- saved training configurations,
- saved model checkpoints,
- evaluation scripts.

Every experiment should ideally record:

```text
Git commit
dataset version
configuration
model checkpoint
training hyperparameters
evaluation results
```

This allows results to be reproduced.

---

# 90. Git Structure

The project uses the branch:

```text
Full-Pipeline
```

The training files are now intended to be tracked:

```text
darkflow/training/__init__.py
darkflow/training/dataset.py
darkflow/training/losses.py
darkflow/training/train.py
darkflow/training/validate_data.py
```

The `.gitignore` was changed from:

```gitignore
training/
```

to:

```gitignore
/training/
```

This is important because:

```text
training/
```

could also match:

```text
darkflow/training/
```

whereas:

```text
/training/
```

targets only the repository-root `training/` directory.

Python cache files remain ignored through:

```gitignore
__pycache__/
*.py[cod]
```

---

# 91. Why Generated Results Should Not Be Committed

Directories such as:

```text
results/
checkpoints/
training/
```

can contain very large generated artifacts.

These should generally remain outside Git.

Git should track:

```text
source code
configuration
documentation
small metadata
```

rather than:

```text
large model checkpoints
thousands of .npy files
generated predictions
datasets
```

---

# 92. Important Development Principle

The pipeline has been designed so that each stage has a clear contract.

### SEA-RAFT stage

Input:

```text
image pair
```

Output:

```text
F_sea
```

### Target stage

Input:

```text
F_sea + F_gt
```

Output:

```text
M_obs_GT
```

### Feature stage

Input:

```text
image pair
```

Output:

```text
Gradient + Localised Norm
```

### Observability model

Input:

```text
Gradient + Localised Norm
```

Output:

```text
M_obs_pred
```

### Flow model

Input:

```text
F_sea + Gradient + Localised Norm + M_obs_pred
```

Output:

```text
F_pred
```

### Loss

Input:

```text
F_pred + F_gt
M_obs_pred + M_obs_GT
```

Output:

```text
L_total
```

This separation makes debugging much easier.

---

# 93. Debugging Strategy

If SEA-RAFT predictions look wrong:

```text
Check:
models/infer_sea_raft.py
checkpoint
device
image paths
```

If M_obs_GT looks wrong:

```text
Check:
flow_gt
F_sea
flow_error()
sigma
```

If features look wrong:

```text
Check:
gradient.py
localised_norm.py
image normalization
image dimensions
```

If training dataset fails:

```text
Check:
cached file paths
shape
dtype
finite values
split configuration
```

If model fails:

```text
Check:
channel counts
tensor shapes
device
dtype
```

If training loss is unstable:

```text
Check:
learning rate
loss weights
input normalization
gradient magnitudes
```

---

# 94. Important Anti-Leakage Checklist

Before declaring the experiment valid, verify:

```text
[ ] F_gt is never supplied to the model
[ ] M_obs_GT is never supplied to FlowRefinementNet
[ ] Test scenes are never used for training
[ ] Validation scenes are never used for training
[ ] Hyperparameters are not tuned on test data
[ ] SEA-RAFT predictions are generated independently of ground truth
[ ] Feature extraction uses only input images
```

This is critical for a research-quality experiment.

---

# 95. Complete Dependency Graph

```text
RAW DATASET
│
├── image_1
├── image_2
└── flow_gt
│
├───────────────────────────────┐
│                               │
▼                               ▼
SEA-RAFT                    Feature Extractor
│                               │
▼                               ├── Gradient
F_sea                           └── Localised Norm
│
├──────────────┐
│              │
▼              ▼
F_gt          F_sea
│              │
└──────┬───────┘
       ▼
    EPE Error
       │
       ▼
   M_obs_GT
       │
       │
       │      Gradient
       │         +
       │    Localised Norm
       │         │
       │         ▼
       │   ObservabilityNet
       │         │
       │         ▼
       │    M_obs_pred
       │         │
       └─────────┼──────────────┐
                 │              │
                 ▼              ▼
               F_sea       Image Features
                 │              │
                 └──────┬───────┘
                        ▼
                 FlowRefinementNet
                        │
                        ▼
                      F_pred
                        │
                 ┌──────┴──────┐
                 ▼             ▼
               F_gt        M_obs_GT
                 │             │
                 ▼             ▼
              L_flow         L_obs
                 │             │
                 └──────┬──────┘
                        ▼
                     L_total
```

---

# 96. Mental Model for Another LLM

If another LLM needs to understand the entire project quickly, the most important conceptual summary is:

```text
DarkFlow-X does NOT try to replace SEA-RAFT.

SEA-RAFT gives a baseline optical-flow prediction.

The problem is that extreme illumination makes some regions
visually unreliable.

DarkFlow-X therefore extracts image evidence and learns an
observability map.

The observability network answers:

    "Where should I trust the available motion evidence?"

The flow refinement network then receives:

    baseline flow
    +
    image evidence
    +
    predicted observability

and learns to produce a corrected flow.

Ground-truth flow is used only during training.

The ground-truth flow is compared with SEA-RAFT's prediction
to construct a continuous observability target.

Therefore the complete learning objective is:

    Learn observability
          +
    Improve optical flow
          =
    DarkFlow-X
```

---

# 97. Current Development Milestone

At the current stage, the project has successfully progressed from a conceptual architecture to a working modular implementation.

Implemented:

```text
[✓] Configuration
[✓] Dataset discovery
[✓] .flo parsing
[✓] SEA-RAFT integration
[✓] SEA-RAFT output caching
[✓] M_obs_GT generation
[✓] Gradient feature
[✓] Localised Norm feature
[✓] Observability network
[✓] Flow refinement network
[✓] Joint loss
[✓] Training dataset
[✓] Training loop
[✓] Real-data validator
[✓] Forward-pass tests
[✓] Loss tests
[✓] Backward-pass tests
[✓] Optimizer tests
[✓] Git integration
```

Still pending:

```text
[ ] Execute complete preprocessing on real Darkness dataset
[ ] Validate all real-data caches
[ ] Train on real data
[ ] Tune hyperparameters
[ ] Evaluate validation scenes
[ ] Run final test evaluation
[ ] Perform severity-wise analysis
[ ] Perform ablation experiments
[ ] Finalize Localised Norm research definition
[ ] Finalize observability formulation/hyperparameters
[ ] Optimize SEA-RAFT model loading
```

---

# 98. Immediate Next Steps

The recommended order from this point is:

## Step 1

Move/use the repository on the machine containing the Darkness dataset and GPU.

## Step 2

Configure:

```text
dataset.root
searaft.device
checkpoint path
```

## Step 3

Run a very small test:

```text
one scene
one severity
few image pairs
```

## Step 4

Verify:

```text
F_sea
Gradient
Localised Norm
M_obs_GT
```

visually and numerically.

## Step 5

Run:

```text
validate_data.py
```

## Step 6

Train on a small subset.

## Step 7

Verify loss decreases and model parameters update.

## Step 8

Scale to the full training dataset.

## Step 9

Evaluate on validation scenes.

## Step 10

Run final test only after all design decisions and hyperparameters are frozen.

---

# 99. Final Research Pipeline

The intended final system can be summarized as:

\[
(I_1,I_2)
\rightarrow
F_{SEA}
\]

\[
(I_1,I_2)
\rightarrow
(G,N_{local})
\]

\[
(G,N_{local})
\rightarrow
M_{obs}^{pred}
\]

\[
(F_{SEA},G,N_{local},M_{obs}^{pred})
\rightarrow
F_{pred}
\]

Training supervision:

\[
F_{SEA},F_{GT}
\rightarrow
M_{obs}^{GT}
\]

and:

\[
L_{total}
=
\lambda_{obs}
L_{obs}
+
\lambda_{flow}
L_{flow}
\]

The final goal is therefore:

\[
\boxed{
\text{Reliable Optical Flow Under Extreme Illumination}
}
\]

through:

\[
\boxed{
\text{Baseline Flow}
+
\text{Image Evidence}
+
\text{Learned Observability}
\rightarrow
\text{Refined Flow}
}
\]

---

# 100. One-Sentence Project Definition

**DarkFlow-X is an observability-guided optical-flow refinement framework that uses image-derived evidence to identify unreliable motion regions under extreme low-light and glare conditions, and uses this learned observability to improve a baseline SEA-RAFT flow estimate.**

---

# Appendix A — Key Files and Responsibilities

| File | Responsibility |
|---|---|
| `darkflow/configs/darkflow.yaml` | Central configuration |
| `darkflow/datasets/darkness_dataset.py` | Raw Darkness dataset discovery and `.flo` loading |
| `darkflow/features/gradient.py` | Sobel gradient feature |
| `darkflow/features/localised_norm.py` | Current provisional Localised Norm |
| `darkflow/utils/flow_io.py` | Flow I/O, EPE, observability conversion |
| `darkflow/pipeline/generate_searaft.py` | Generate cached SEA-RAFT predictions |
| `darkflow/pipeline/prepare_targets.py` | Generate M_obs_GT |
| `darkflow/pipeline/generate_features.py` | Generate image features |
| `darkflow/models/observability_net.py` | Predict M_obs_pred |
| `darkflow/models/flow_refinement_net.py` | Predict refined optical flow |
| `darkflow/training/dataset.py` | Assemble training samples |
| `darkflow/training/losses.py` | Flow, observability and joint losses |
| `darkflow/training/train.py` | Training loop |
| `darkflow/training/validate_data.py` | Real-data cache validation |
| `models/infer_sea_raft.py` | Existing SEA-RAFT inference interface |
| `third_party/SEA-RAFT/` | SEA-RAFT implementation |
| `checkpoints/sea_raft_spring_M/` | SEA-RAFT checkpoint |

---

# Appendix B — Quick Command Reference

Activate environment:

```bash
source venv/bin/activate
```

Check Python:

```bash
python --version
```

Check CUDA:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Generate SEA-RAFT:

```bash
python -m darkflow.pipeline.generate_searaft --split train
```

Generate targets:

```bash
python -m darkflow.pipeline.prepare_targets --split train
```

Generate features:

```bash
python -m darkflow.pipeline.generate_features --split train
```

Validate:

```bash
python -m darkflow.training.validate_data --split train --max-samples 50
```

Train:

```bash
python -m darkflow.training.train
```

---

# Appendix C — Non-Negotiable Architectural Rules

1. **Do not feed F_gt to the model.**

2. **Do not feed M_obs_GT to FlowRefinementNet.**

3. **FlowRefinementNet must receive M_obs_pred.**

4. **M_obs_GT must be derived from SEA-RAFT error against ground truth.**

5. **Features must be generated using input images only.**

6. **Train/validation/test must remain scene-separated.**

7. **Test data must not influence hyperparameter selection.**

8. **The exact Localised Norm definition is still provisional and must not be treated as a finalized scientific definition.**

9. **SEA-RAFT should remain the baseline reference for comparison.**

10. **Any architectural change should be evaluated through controlled experiments/ablations rather than assumed to improve performance.**

---

# End of Handoff Document