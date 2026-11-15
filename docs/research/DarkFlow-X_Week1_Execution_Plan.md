# DarkFlow-X: 7-Day Sprint & Execution Guide (Week 1)
**Project:** Robust Optical Flow under Adverse Illumination (Course Project)  
**Target Window:** Days 1 to 7 (Phase 1 & Phase 2)  
**Team Allocation:** 3-Person Collaborative Matrix  

---

## 1. Executive Summary & Research Concept

Optical flow estimation algorithms (including deep recurrent architectures like RAFT and SEA-RAFT) fundamentally break down when illumination destroys local correspondence evidence through **severe underexposure/photon noise**, **specular glare**, and **sensor clipping/saturation**.

```
                           [ Frame Pair I_1, I_2 ]
                                      │
            ┌─────────────────────────┼────────────────────────┐
            ▼                         ▼                        ▼
    [ Standard RGB ]       [ Gain-Invariant R ]     [ Observability Map M ]
    (SEA-RAFT Encoder)      [I_norm, G_x, G_y]       (Local SNR x Not-Clipped)
            │                         │                        │
     F_{RGB}, C_{RGB}            F_{robust}              M \downarrow_{1/8}
            │                         │                        │
            └────────────┬────────────┘                        │
                         ▼                                     │
           [ Zero-Init Residual Fusion ]                       │
           F_i = F_{RGB} + W_f * [F_{rob}, M]                  │
           C   = C_{RGB}   + W_c * M                           │
                         │                                     │
                         ▼                                     │
           [ SEA-RAFT Correlation Volume ]                     │
                         │                                     │
                         ▼                                     │
           [ Recurrent GRU Flow Update ]                       │
                         │                                     │
            ┌────────────┴─────────────────────────────────────┤
            ▼                                                  ▼
     Flow Prediction (u, v)                         Uncertainty Head
     (Mixture-of-Laplace Loss)                 Concatenates M \downarrow_1 -> s(x)
```

**DarkFlow-X** augments SEA-RAFT(S) with:
1. **Gain-Invariant Structure Branch ($R$):** Contrast-normalized intensity and noise-damped normalized gradients mapped through a 3-block CNN into features $F_{\text{robust}}$.
2. **Analytical Observability Map ($M$):** Explicit local signal-to-noise ratio combined with a non-clipped mask, injected via zero-initialized residual fusion ($W_f=0, W_c=0$) into features and the Mixture-of-Laplace (MoL) uncertainty head.
3. **Regional Evaluation:** Demonstrating that DarkFlow-X outperforms a standard adverse-trained baseline ($A_0$) specifically where physical evidence is destroyed, while improving uncertainty calibration (AUSE).

---

## 2. Project Architecture & 2-Week Overview

```mermaid
timeline
    title 2-Week Course Project Timeline
    section Week 1 (Days 1 - 7)
        Days 1 - 3 : Setup, deterministic corruptions, zero-shot baselines (B0, B1, B2)
        Day 3 Sync : Gate G1 calibration review
        Days 4 - 6 : Train A0 baseline, build DarkFlow-X modules, lost-evidence masks
        Day 7 Sync : Gate G2 check (A0 > B2) & Step-0 invariance verification
    section Week 2 (Days 8 - 14)
        Days 8 - 10 : Train DarkFlow-X (A3), AUSE uncertainty evaluation
        Days 11 - 12 : Sintel held-out & real noisy KITTI checks
        Days 13 - 14 : Final qualitative heatmaps, slides & report write-up
```

---

## 3. Days 1 to 3: Kickoff, Environment & Zero-Shot Baselines

The goal of Days 1–3 is to establish an unshakeable empirical baseline: prove that standard models break under adverse lighting, prove that naive enhancement (CLAHE) does not solve the problem, and calibrate corruption severities ($S_0\text{--}S_4$).

```mermaid
flowchart LR
    subgraph P1["Person 1 (Data & Corruptions)"]
        A1["configs/split.yaml"] --> A2["corruption/ engine (S0-S4)"]
        A2 --> A3["Generate frozen val set (30 pairs)"]
    end

    subgraph P2["Person 2 (Environment & Backbones)"]
        B1["Setup venv & dependencies"] --> B2["Download TartanAir ckpts"]
        B2 --> B3["models/infer_baseline.py"]
    end

    subgraph P3["Person 3 (Metrics & Evaluation)"]
        C1["metrics/ (EPE, Fl, SNR)"] --> C2["baselines/clahe.py"]
        C2 --> C3["evaluate_calibration.py"]
    end

    A3 --> Collab["<b>DAY 3 SYNC: GATE G1</b><br>Run P3's eval harness on P1's val set using P2's model wrapper"]
    B3 --> Collab
    C3 --> Collab
```

### Person 1: Dataset Splits & Deterministic Corruption Engine

#### Responsibilities & Files
- `configs/split.yaml`: Fixed scene splits for MPI-Sintel.
- `corruption/seeds.py`: Deterministic seed generation.
- `corruption/{linearize,darkness,glare,clipping,combined}.py`: Physics-based corruptions.
- `data/val_corrupted/`: 30 pre-generated validation image pairs across severities $S_0\text{--}S_4$.

#### Implementation Steps
1. **Scene Split (`configs/split.yaml`):**  
   From MPI-Sintel (23 training scenes), isolate:
   - **Validation (3 scenes):** `alley_2`, `ambush_4`, `bamboo_1` (mix of fast and slow motion).
   - **Test (5 scenes):** `cave_2`, `market_2`, `mountain_1`, `shaman_2`, `sleeping_1`.
   - **Train (15 scenes):** Remaining scenes.
2. **Deterministic Seeding (`corruption/seeds.py`):**  
   Use SHA-256 with NumPy's `PCG64` (never use Python's random `hash()`):
   ```python
   import hashlib
   import numpy as np

   def get_generator(dataset, scene, frame, family, level, engine_version="v1.0"):
       key = f"{dataset}/{scene}/{frame}/{family}/{level}/{engine_version}"
       seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
       return np.random.Generator(np.random.PCG64(seed))
   ```
3. **Corruption Modules (`corruption/`):**
   - **Linearize:** $x = I^{2.2}$; de-linearize: $I_{\text{out}} = \text{clip}(x, 0, 1)^{1/2.2}$.
   - **Darkness (`darkness.py`):** Optical scaling $x' = r \cdot x$ ($r \in [1/4, 1/16, 1/64, 1/256]$ for $S_1\text{--}S_4$). Apply Poisson shot noise ($K = 4000 e^-$) and Gaussian read noise ($\sigma_r = 3 e^-$). Apply auto-gain: $y' = y / (r \cdot K)$.
   - **Glare (`glare.py`):** Additive Gaussian intensity cores with wide halos ($1, 2, 3, 4$ sources for $S_1\text{--}S_4$).
   - **Clipping (`clipping.py`):** Scale linear intensities such that the top 95th, 85th, 70th, 50th percentile reaches 1.0 (clipping $5\%, 15\%, 30\%, 50\%$).
   - **Combined (`combined.py`):** Apply in physical order: Darkness $\to$ Glare $\to$ Sensor Clipping.

#### Verification
- Generate corrupted pairs for 2 sample images twice; run `assert np.array_equal(pass_1, pass_2)` to guarantee byte-exact determinism.

---

### Person 2: Environment, Dependencies & Inference Wrapper

#### Responsibilities & Files
- Virtual environment with PyTorch and CUDA.
- `third_party/SEA-RAFT` repository integration.
- Checkpoint management: `Tartan-C-T432x960-S.pth` and `raft-things.pth`.
- `models/infer_baseline.py`: Standalone inference wrapper.

#### Implementation Steps
1. **Environment Setup:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   pip install numpy scipy scikit-image pyyaml opencv-python matplotlib tqdm
   ```
2. **Clone Backbone Repositories:**
   ```bash
   mkdir -p third_party models checkpoints
   cd third_party
   git clone https://github.com/LA3D/SEA-RAFT.git
   git clone https://github.com/princeton-vl/RAFT.git
   cd ..
   ```
3. **Download Pretrained Weights (Synthetic Only):**
   - **RAFT:** Download `raft-things.pth` (trained on FlyingChairs + FlyingThings3D).
   - **SEA-RAFT(S):** Download `Tartan-C-T432x960-S.pth` (trained on TartanAir + Chairs + Things).  
   *(Never use `raft-sintel.pth` or `raft-kitti.pth` as they leak evaluation data).*
4. **Write Unified Inference Wrapper (`models/infer_baseline.py`):**
   ```python
   def run_inference(model_name: str, img1_path: str, img2_path: str, device="cuda") -> dict:
       """
       Loads images, normalizes to model format, executes forward pass.
       Returns:
           {
               'flow': np.ndarray of shape (2, H, W),
               'uncertainty': np.ndarray of shape (H, W) or None
           }
       """
   ```

#### Verification
- Run `infer_baseline.py` on a standard clean pair for RAFT and SEA-RAFT. Verify the output shape is `(2, H, W)` with reasonable motion vectors (mean magnitude $5\text{--}20\text{ px}$, zero `NaN`s).

---

### Person 3: Evaluation Metrics, Baseline Enhancement & Visualizer

#### Responsibilities & Files
- `metrics/epe.py`: Vectorized Endpoint Error with valid-pixel masking.
- `metrics/kitti_fl.py`: KITTI outlier rate metric.
- `baselines/clahe.py`: Enhance-then-flow baseline ($B_1$).
- `visualizer.py`: 4-panel publication-ready figure generator.
- `evaluate_calibration.py`: Gate G1 validation script.

#### Implementation Steps
1. **Implement Core Metrics (`metrics/`):**
   - **EPE:** $\text{EPE}(u, u_{\text{gt}}) = \sqrt{(u_x - u_{gt,x})^2 + (u_y - u_{gt,y})^2}$, averaged over pixels where `valid == 1`.
   - **KITTI Outlier ($\text{Fl}$):** Outlier if $\text{EPE} > 3.0\text{ px}$ **and** $\text{EPE} > 0.05 \cdot \|u_{\text{gt}}\|_2$.
2. **Implement Baseline Enhancement (`baselines/clahe.py`):**
   - Baseline $B_1$ (CLAHE $\to$ RAFT): Convert RGB to YCrCb, apply CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`) to Y channel, reconstruct RGB, and pass to flow model.
3. **Build Multi-Panel Visualizer (`visualizer.py`):**
   - Create side-by-side visualization:
     `[ Corrupted Frame 1 | GT Flow | Predicted Flow (Color Wheel) | EPE Error Heatmap ]`
4. **Build Gate G1 Script (`evaluate_calibration.py`):**
   - Measures mean SSIM, PSNR, and zero-shot RAFT EPE across $S_0\text{--}S_4$.

#### Verification
- Unit-test `epe.py` and `kitti_fl.py` on synthetic $10 \times 10$ matrices with hand-computed expected outputs.

---

### Day 3 Team Collaboration: Gate G1 Milestone

On Day 3, combine components to produce the **Calibration Milestone Table**:

```bash
python evaluate_calibration.py \
  --data_dir data/val_corrupted \
  --models raft,clahe_raft,sea_raft \
  --output results/gate_g1_calibration.csv
```

#### Passing Criteria for Gate G1
1. **Monotonicity:** SSIM and PSNR drop monotonically from $S_1$ to $S_4$.
2. **Degradation:** Zero-shot RAFT EPE increases monotonically from $S_1$ to $S_4$.
3. **Problem Validation:** By $S_2$, EPE is noticeably degraded relative to clean $S_0$, and CLAHE ($B_1$) does not resolve the degradation.

---

## 4. Days 4 to 7: Adverse Baseline ($A_0$) & DarkFlow-X Architecture

With the pipeline verified, Days 4–7 establish the adverse-trained benchmark ($A_0$) and build the DarkFlow-X architecture.

```mermaid
flowchart TD
    subgraph P1["Person 1 (Data & Masks)"]
        D1["Build PyTorch Training Dataset<br>(50% clean / 50% corrupted)"] --> D2["Implement gt_mask.py<br>(Ground-truth lost-evidence mask)"]
        D2 --> D3["Precompute val masks in data/val_masks/"]
    end

    subgraph P2["Person 2 (Train A0 & Build Model)"]
        M1["Train A0 (Adverse SEA-RAFT, 4k steps)<br>Save checkpoints/A0_baseline.pth"] --> M2["Implement representation/<br>(I_norm, damped gradients, M)"]
        M2 --> M3["Implement models/darkflowx.py<br>(Zero-init fusion + MoL hook)"]
    end

    subgraph P3["Person 3 (A0 Eval & AUSE)"]
        E1["Upgrade metrics/regions.py<br>(Overall, Observable, Low-Obs)"] --> E2["Evaluate A0 vs B2<br>(Gate G2 Verification)"]
        E2 --> E3["Build metrics/ause.py<br>(Sparsification curves & AUSE)"]
    end

    D1 --> M1
    M1 --> E2
    D3 --> E2
    M3 --> Sync["<b>DAY 7 SYNC: GATE G2 & STEP-0 CHECK</b><br>• Verify A0 beats B2 on corrupted scenes<br>• Verify DarkFlow-X Step-0 output matches A0 exactly"]
    E2 --> Sync
```

### Person 1: Online Training Sampler & Lost-Evidence Mask

#### Responsibilities & Files
- `dataset.py`: PyTorch online training sampler with on-the-fly corruptions.
- `corruption/gt_mask.py`: Evaluation mask computation with forward GT flow warping.
- `data/val_masks/`: Precomputed binary masks for validation scenes.

#### Implementation Steps
1. **Online PyTorch Training Dataset (`dataset.py`):**
   ```python
   class SintelTrainingDataset(Dataset):
       def __getitem__(self, idx):
           img1, img2, flow = self.load_clean_pair(idx)
           
           # 50% clean, 50% corrupted (uniform over: dark, glare, clipping, combined)
           if random.random() < 0.5:
               family = random.choice(["darkness", "glare", "clipping", "combined"])
               level = random.choice(["S1", "S2", "S3", "S4"])
               img1, img2 = apply_corruption(img1, img2, family, level)
           
           # Geometric crops: 368 x 768, random flip
           return self.augment(img1, img2, flow)
   ```
2. **Ground-Truth Lost-Evidence Mask (`corruption/gt_mask.py`):**
   - Dark mask: Linear signal $K \cdot r \cdot x$ against noise floor has expected $\text{SNR} < 1.0$.
   - Clipped mask: Any channel reaches saturation $\ge 0.98$.
   - Glare mask: Glare intensity accounts for $>50\%$ of pixel value.
   - **Forward Correspondence Warping:** A pixel in frame 1 is low-observability if it is destroyed in frame 1 **or** its GT correspondence in frame 2 is destroyed:
     $$M_{\text{lost}}(\mathbf{x}) = M_1(\mathbf{x}) \lor \text{warp}\big(M_2, \mathbf{x} + \mathbf{u}_{\text{gt}}\big)$$

#### Deliverables
- Hand `dataset.py` to Person 2 on Day 4 for baseline training.
- Save precomputed masks in `data/val_masks/` for Person 3 by Day 6.

---

### Person 2: Baseline Training ($A_0$) & DarkFlow-X Architecture

#### Responsibilities & Files
- `train_course.py`: Lightweight 4,000-step training loop.
- `checkpoints/A0_baseline.pth`: Saved adverse-trained weights.
- `representation/structure.py`: Gain-invariant representations.
- `models/darkflowx.py`: Full model with zero-initialized fusion.

#### Implementation Steps
1. **Train Adverse Baseline $A_0$ (Days 4–5):**
   - Fine-tune SEA-RAFT(S) from `Tartan-C-T432x960-S.pth` for **4,000 steps** on Person 1's dataset.
   - Settings: AdamW, lr $10^{-4}$, 1-cycle cosine schedule, batch size 4, crop $368 \times 768$, mixed precision.
   - Execution time: $\approx 1.5\text{--}2.5\text{ hours}$ on a single GPU.
   - Save weights to `checkpoints/A0_baseline.pth` and hand to Person 3.
2. **Implement Gain-Invariant Structure Branch (`representation/structure.py`):**
   - Excess signal normalized intensity ($7 \times 7$ window):
     $$I_{\text{norm}} = \frac{I - \mu_w}{\sigma_w + \max(\epsilon_0, 2\sigma_n)}$$
   - Noise-damped normalized gradients (prevents unit-norm noise explosion):
     $$\tilde{G}_x = \frac{\nabla_x I}{\|\nabla I\| + 2\sigma_n + \epsilon}, \quad \tilde{G}_y = \frac{\nabla_y I}{\|\nabla I\| + 2\sigma_n + \epsilon}$$
   - 3-block stride-2 CNN mapping $R = [I_{\text{norm}}, \tilde{G}_x, \tilde{G}_y]$ to $64$-channel $F_{\text{robust}}$ at $1/8$ resolution.
3. **Implement Observability Map & Fusion (`models/darkflowx.py`):**
   - Compute analytical $M$ using excess signal variance:
     $$M = \sigma\left(2 \cdot \left(\log \frac{\sqrt{\max(0, \sigma_w^2 - \sigma_n^2)}}{\sigma_n + \delta} - \log 2.0\right)\right) \cdot (1 - \text{clipped})$$
   - Average-pool $M$ to $1/8$ scale ($M \downarrow_{1/8}$).
   - **Zero-Initialized Fusion:**
     $$F_i = F_i^{\text{RGB}} + W_f * [F_{\text{robust}}, M \downarrow_{1/8}], \quad C = C^{\text{RGB}} + W_c * M \downarrow_{1/8}$$
     Initialize weights $W_f$ and $W_c$ to **strictly zero**.
   - Concatenate $M \downarrow_{1/8}$ to the input of SEA-RAFT's Mixture-of-Laplace uncertainty head.

#### Deliverables
- Checkpoint `checkpoints/A0_baseline.pth`.
- Working `DarkFlowX` model class passing step-zero identity checks.

---

### Person 3: Regional Evaluation, $A_0$ Benchmarking & AUSE Metric

#### Responsibilities & Files
- `metrics/regions.py`: Evaluates EPE conditioned on observability masks.
- `metrics/ause.py`: Sparsification curves and AUSE score calculation.
- Milestone comparison table ($A_0$ vs. $B_2$).

#### Implementation Steps
1. **Regional Metric Breakdown (`metrics/regions.py`):**
   Evaluate EPE pooled into three regions using Person 1's masks:
   - **Overall EPE:** All valid GT pixels.
   - **Observable EPE:** Pixels where evidence is preserved ($M_{\text{lost}} == 0$).
   - **Low-Observability EPE:** Pixels where evidence is destroyed ($M_{\text{lost}} == 1$).
2. **Benchmark $A_0$ against Zero-Shot $B_2$:**
   Run evaluation across validation severities $S_0\text{--}S_4$ to confirm Gate G2:

| Model | Clean EPE ($S_0$) | Corrupted EPE ($S_2$) | Corrupted EPE ($S_4$) | Low-Obs EPE ($S_4$) |
| :--- | :---: | :---: | :---: | :---: |
| $B_2$ (Zero-Shot SEA-RAFT) | Reference | High | Very High | Severe Breakdown |
| $A_0$ (Adverse-Trained) | ≈ $B_2$ | **30–50% ↓** | **30–50% ↓** | *Benchmark to beat* |

3. **Implement AUSE Sparsification Metric (`metrics/ause.py`):**
   - For an image, sort pixels by predicted uncertainty $s(x)$ in descending order.
   - Remove fractions $f \in [0.0, 0.05, 0.1, \dots, 0.95]$ of the most uncertain pixels and record the mean EPE of remaining pixels.
   - Repeat with oracle sorting (sorting by true EPE).
   - Compute area between the model sparsification curve and the oracle curve:
     $$\text{AUSE} = \int_0^1 \big(\text{EPE}_{\text{model}}(f) - \text{EPE}_{\text{oracle}}(f)\big) \, df$$

#### Deliverables
- Verified Gate G2 benchmark table.
- Standalone function `evaluate_uncertainty(model, val_loader)` returning AUSE and generating curve plots.

---

### Day 7 Team Collaboration: Gate G2 & Step-Zero Verification

On Day 7, the team executes two mandatory verification steps before advancing to Week 2:

#### Check 1: Gate G2 Validation
- Confirm that $A_0$ achieves significantly lower corrupted EPE ($S_2\text{--}S_4$) than zero-shot $B_2$.
- If $A_0$ fails to beat $B_2$, verify learning rate warm-up and gradient clipping before proceeding.

#### Check 2: Step-Zero Invariance Test
Run this standalone script to confirm zero-initialization functions correctly:
```python
# test_zero_init.py
import torch
from models.infer_baseline import load_model as load_sea_raft
from models.darkflowx import DarkFlowX

x1, x2 = torch.randn(1, 3, 368, 768).cuda(), torch.randn(1, 3, 368, 768).cuda()

model_a0 = load_sea_raft("checkpoints/A0_baseline.pth").cuda()
model_dfx = DarkFlowX(checkpoint="checkpoints/A0_baseline.pth").cuda()  # W_f=0, W_c=0

with torch.no_grad():
    out_a0 = model_a0(x1, x2)
    out_dfx = model_dfx(x1, x2)

max_diff = torch.max(torch.abs(out_a0["flow"] - out_dfx["flow"])).item()
print(f"Discrepancy at Step 0: {max_diff:.8e}")
assert max_diff < 1e-5, "Zero-init failed! Architecture changes output prior to training."
print(">>> Step-Zero Invariance Confirmed!")
```

---

## 5. Summary Checklist of Week 1 Deliverables

| Day | Person 1 (Data & Physics) | Person 2 (Architecture & Training) | Person 3 (Metrics & Evaluation) |
| :---: | :--- | :--- | :--- |
| **Day 1** | `configs/split.yaml`, `corruption/seeds.py` | Virtual environment, clone SEA-RAFT/RAFT | `metrics/epe.py`, `metrics/kitti_fl.py` |
| **Day 2** | `corruption/{linearize,darkness,glare,clipping}.py` | Download synthetic weights, `infer_baseline.py` | `baselines/clahe.py`, `visualizer.py` |
| **Day 3** | Generate `data/val_corrupted/` (30 pairs) | Verify zero-shot clean inference | Run Gate G1 benchmark (`evaluate_calibration.py`) |
| **Day 4** | Build online training loader `dataset.py` | Start 4,000-step training of $A_0$ | Unit-test regional masking functions |
| **Day 5** | Implement `corruption/gt_mask.py` | Save `checkpoints/A0_baseline.pth` | Build `metrics/ause.py` |
| **Day 6** | Precompute `data/val_masks/` | Build `representation/structure.py` & CNN | Evaluate $A_0$ vs $B_2$ on validation set |
| **Day 7** | Verify mask alignment with GT flow | Complete `DarkFlowX` model & zero-init | Run Gate G2 review & `test_zero_init.py` |

---

## 6. Preview of Week 2 Execution (Days 8 to 14)

With Week 1 complete, the remaining workload is focused and contained:
- **Days 8–10:** Train DarkFlow-X ($A_3$) for 4,000 steps using the identical schedule as $A_0$.
- **Days 11–12:** Run final evaluation comparing $A_3$ vs. $A_0$:
  - Low-observability EPE (headline accuracy result).
  - AUSE curves (headline uncertainty result).
  - Sanity check on the noisiest 10% of KITTI-2015.
- **Days 13–14:** Generate 4-panel visual figures and write the final project report.
