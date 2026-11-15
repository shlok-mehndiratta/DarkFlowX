# DarkFlow-X v2 — Summary of Changes & Rationale

### 1. Observability-Gated Residual Flow Refinement
* **Change:** Changed $F_{\text{pred}} = \text{Head}(\text{Features})$ to:
  $$F_{\text{pred}} = F_{\text{sea}} + (1 - M_{\text{obs}}^{\text{pred}}) \odot \Delta F$$
* **Why:** In v1, the network predicted optical flow from scratch, destroying SEA-RAFT’s accuracy on observable pixels ($0.33\text{ px} \to 3.28\text{ px}$). v2 only learns a residual $\Delta F$ and strictly preserves SEA-RAFT on reliable pixels ($M_{\text{obs}} \approx 1 \implies \text{gate} \approx 0$).

### 2. Zero-Initialized Residual Head
* **Change:** The weights and bias of the final $1 \times 1$ conv layer predicting $\Delta F$ are initialized to exact zero (`weight=0, bias=0`).
* **Why:** Guarantees that at epoch 0 step 0, $\Delta F \equiv 0 \implies F_{\text{pred}} \equiv F_{\text{sea}}$. DarkFlow-X starts with 100% SEA-RAFT accuracy ($5.71\text{ px}$ overall, $0.33\text{ px}$ observable) and can only improve or maintain it.

### 3. Dilated Residual Blocks (Receptive Field $> 125\text{ px}$)
* **Change:** Replaced 5 standard $3 \times 3$ convs with Dilated Residual Blocks ($d \in [1, 2, 4, 8, 16]$).
* **Why:** v1 had a tiny 13 px receptive field, unable to reach the boundaries of dark shadows or glare halos. Dilated convs expand the receptive field to $>125\text{ px}$ without downsampling, allowing spatial diffusion of motion cues from observable edges into pitch-black regions.

### 4. Dilated Residual Observability Network
* **Change:** Upgraded `ObservabilityNet` with dilated blocks ($d \in [1, 2, 4, 8]$) and residual skip-connections.
* **Why:** Expands spatial context to distinguish true evidence loss from smooth textures and eliminates vanishing gradients during joint backprop.

### 5. Multi-Task Loss Rebalancing
* **Change:** Set default $\lambda_{\text{obs}} = 10.0$ (up from $1.0$) in `darkflow.yaml` and `losses.py`.
* **Why:** In v1, flow loss ($EPE \approx 8\text{--}10$) overpowered observability MSE ($\approx 0.14$) by 60:1. Scaling $\lambda_{\text{obs}} = 10.0$ balances gradient magnitudes between the two tasks.

### 6. Validation Real-Time SEA-RAFT Delta Tracking
* **Change:** `train.py` computes validation baseline SEA-RAFT EPE and logs the live delta $(\Delta = \text{DFX} - \text{Base})$.
* **Why:** Immediate real-time confirmation on stdout during training showing whether the model is beating SEA-RAFT.

### 7. Training CLI Flexibility
* **Change:** Added `--epochs`, `--batch-size`, and `--lr` CLI arguments to `darkflow.training.train`.
* **Why:** Enables running quick test sweeps (e.g. `--epochs 5 --batch-size 8`) without modifying yaml files.
