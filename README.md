# DarkFlow-X

**Optical Flow Under Extreme Low Light and Glare**

This repository contains the initial baseline implementation for **DarkFlow-X** using **SEA-RAFT** on the original, uncorrupted **Sintel Clean** dataset.

The current stage establishes a strong optical-flow baseline before introducing the DarkFlow-X illumination-corruption pipeline and subsequent model extensions.

---

## 1. Current Objective

The current pipeline is intentionally simple:

```text
Sintel Clean Image Pairs
          ↓
       SEA-RAFT
          ↓
  Predicted Optical Flow
          ↓
   Saved Flow Results
```

At this stage, **no image corruption, illumination transformation, uncertainty modeling, or DarkFlow-X CNN modifications are applied**.

The purpose is to obtain baseline optical-flow predictions on the original Sintel data. These results will later be used as the starting point for the DarkFlow-X experiments.

---

## 2. Repository Structure

```text
DarkFlow-X/
│
├── data/
│   ├── test_images/
│   └── test_pairs.csv
│
├── models/
│   ├── infer_sea_raft.py
│   └── run_searaft_sintel.py
│
├── third_party/
│   └── SEA-RAFT/
│       ├── core/
│       ├── config/
│       ├── scripts/
│       ├── train.py
│       ├── evaluate.py
│       └── ...
│
├── requirements.txt
├── .gitignore
└── README.md
```

The following directories are **not stored in Git** because they are large or generated:

```text
training/       # Sintel dataset
checkpoints/    # SEA-RAFT model checkpoint
results/        # Generated inference results
```

After setup, the local directory will look like:

```text
DarkFlow-X/
├── data/
├── models/
├── third_party/
├── training/
├── checkpoints/
├── results/
├── requirements.txt
└── README.md
```

---

# 3. Requirements

## Hardware

For the full Sintel run, a CUDA-enabled GPU is recommended.

The code supports:

- CUDA GPU — recommended for full dataset
- Apple MPS — supported for Mac
- CPU — supported but significantly slower

For the group project, use **CUDA** on the GPU machine.

---

## Software

Recommended:

- Python 3.10 or 3.11
- CUDA-compatible PyTorch installation
- Git

---

# 4. Clone the Repository

```bash
git clone -b SEA-RAFT git@github.com:shlok-mehndiratta/DarkFlowX.git
cd DarkFlow-X
```

If SSH is not configured:

```bash
git clone -b SEA-RAFT https://github.com/shlok-mehndiratta/DarkFlowX.git
cd DarkFlow-X
```

---

# 5. Create Python Environment

Create a virtual environment:

```bash
python3 -m venv venv
```

Activate it:

### Linux / GPU server

```bash
source venv/bin/activate
```

### macOS

```bash
source venv/bin/activate
```

Upgrade pip:

```bash
pip install --upgrade pip
```

---

# 6. Install Dependencies

Install the project dependencies:

```bash
pip install -r requirements.txt
```

For a CUDA GPU machine, make sure the installed PyTorch version has CUDA support.

Check:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

Expected output should contain:

```text
CUDA available: True
```

If CUDA is unavailable, verify the CUDA-compatible PyTorch installation before running the full dataset.

---

# 7. SEA-RAFT Checkpoint

The SEA-RAFT model checkpoint is **not included in Git**.

The required checkpoint is:

```text
model.safetensors
```

Create the following directory:

```bash
mkdir -p checkpoints/sea_raft_spring_M
```

Place the checkpoint here:

```text
checkpoints/
└── sea_raft_spring_M/
    └── model.safetensors
```

The final path must therefore be:

```text
checkpoints/sea_raft_spring_M/model.safetensors
```

The inference scripts expect the checkpoint at this location.

---

# 8. Sintel Dataset

The full **MPI Sintel training dataset** is required for the complete baseline.

The dataset is **not included in this repository** because of its size.

After downloading/extracting Sintel, place the dataset under:

```text
training/
```

The important structure is:

```text
training/
├── clean/
│   ├── alley_1/
│   ├── alley_2/
│   ├── ambush_1/
│   ├── ...
│   └── sleeping_2/
│
├── flow/
│   ├── alley_1/
│   ├── alley_2/
│   ├── ...
│   └── sleeping_2/
│
├── final/
├── invalid/
└── ...
```

The current baseline uses:

```text
training/clean/
```

for the input image pairs and:

```text
training/flow/
```

for the corresponding ground-truth optical flow.

---

# 9. Sintel Frame Pairing

The runner automatically creates consecutive frame pairs.

For example:

```text
frame_0001.png + frame_0002.png
        ↓
SEA-RAFT
        ↓
Predicted flow for frame_0001
        ↓
Compared against:
training/flow/.../frame_0001.flo
```

Therefore:

```text
clean/frame_0001.png
clean/frame_0002.png
```

corresponds to:

```text
flow/frame_0001.flo
```

The flow file represents the ground-truth motion from the first image to the second image.

---

# 10. Quick Test Before Full Dataset

Before running all Sintel scenes, verify that the environment, checkpoint and model are working.

Run:

```bash
python models/run_searaft_sintel.py --start 0 --num-pairs 5 --device cuda
```

This processes only the first five image pairs.

You should see output similar to:

```text
Loading SEA-RAFT...
Using device: cuda

Processing pair 1/5
...
EPE: ...

Processing pair 2/5
...
EPE: ...
```

If this completes successfully, the setup is ready for the full dataset.

---

# 11. Run Full Sintel Clean Baseline

To process the complete Sintel Clean dataset:

```bash
python models/run_searaft_sintel.py --device cuda
```

The script automatically:

1. Finds all Sintel scenes.
2. Finds consecutive clean image pairs.
3. Loads SEA-RAFT.
4. Runs optical-flow inference.
5. Compares predictions against Sintel ground truth.
6. Saves predicted flow.
7. Saves additional inference information and diagnostics.

There are currently **1041 consecutive clean image pairs** across the Sintel scenes.

The complete run should therefore process all available valid consecutive pairs.

---

# 12. Run a Specific Scene

A specific scene can be processed using:

```bash
python models/run_searaft_sintel.py --device cuda --scene alley_1
```

For example:

```bash
python models/run_searaft_sintel.py --device cuda --scene market_2
```

This is useful for debugging or checking individual scenes.

---

# 13. Process the Dataset in Batches

The runner also supports processing a selected range of pairs.

For example:

```bash
python models/run_searaft_sintel.py \
    --start 0 \
    --num-pairs 100 \
    --device cuda
```

To process the next 100:

```bash
python models/run_searaft_sintel.py \
    --start 100 \
    --num-pairs 100 \
    --device cuda
```

This can be useful on a shared GPU machine or when running through a job scheduler.

---

# 14. Output Directory

Generated results are stored under:

```text
results/sea_raft/clean/
```

The structure is:

```text
results/
└── sea_raft/
    └── clean/
        ├── flows/
        │   ├── alley_1/
        │   │   ├── frame_0001.npy
        │   │   ├── frame_0001.flo
        │   │   └── ...
        │   └── ...
        │
        ├── info/
        │   └── ...
        │
        ├── uncertainty/
        │   └── ...
        │
        ├── visualizations/
        │   └── ...
        │
        └── metrics.csv
```

### Flow files

Each predicted optical flow is saved in:

```text
.npy
```

and:

```text
.flo
```

format.

The NumPy flow has shape:

```text
(H, W, 2)
```

where:

```text
flow[..., 0] = horizontal displacement (u)
flow[..., 1] = vertical displacement (v)
```

---

# 15. Important: Results Are Not Committed

Generated results are intentionally excluded from Git:

```text
results/
```

This prevents large experiment outputs from being accidentally committed to the repository.

Each user/machine can generate its own results locally.

---

# 16. Mac / Apple Silicon

For an Apple Silicon Mac with MPS support:

```bash
python models/run_searaft_sintel.py --device mps
```

For example:

```bash
python models/run_searaft_sintel.py \
    --device mps \
    --start 0 \
    --num-pairs 5
```

For the full dataset:

```bash
python models/run_searaft_sintel.py --device mps
```

CUDA is preferred for the full dataset when a suitable GPU is available.

---

# 17. CPU Execution

CPU execution is also supported:

```bash
python models/run_searaft_sintel.py --device cpu
```

However, full-dataset execution on CPU is not recommended because it will be substantially slower.

---

# 18. Useful Options

The runner supports the following options:

```text
--start
--num-pairs
--scene
--device
--iters
--overwrite
--dry-run
```

Example:

```bash
python models/run_searaft_sintel.py \
    --scene alley_1 \
    --device cuda \
    --iters 20
```

To inspect what would be processed without running inference:

```bash
python models/run_searaft_sintel.py \
    --start 0 \
    --num-pairs 5 \
    --dry-run
```

---

# 19. Current Experimental Scope

This repository currently implements the **initial SEA-RAFT baseline** for DarkFlow-X.

Current experiment:

```text
Original Sintel Clean
        ↓
      SEA-RAFT
        ↓
 Optical Flow Prediction
        ↓
       Results
```

The following are **not part of the current baseline**:

- Low-light corruption
- Glare corruption
- Saturation/clipping corruption
- Illumination-invariant feature extraction
- Observability maps
- Uncertainty-aware prediction
- DarkFlow-X CNN
- Optical-flow model retraining

These will be introduced in later stages of the project.

---

# 20. Reproducibility Checklist

Before running the full experiment, verify:

```text
[ ] Repository cloned
[ ] Python environment created
[ ] requirements.txt installed
[ ] CUDA-enabled PyTorch installed
[ ] CUDA available = True
[ ] SEA-RAFT checkpoint placed correctly
[ ] Sintel dataset placed under training/
[ ] training/clean/ exists
[ ] training/flow/ exists
[ ] Quick 5-pair test succeeds
[ ] Full baseline can be started
```

Check the important paths:

```bash
ls checkpoints/sea_raft_spring_M/model.safetensors
```

```bash
ls training/clean
```

```bash
ls training/flow
```

Then run:

```bash
python models/run_searaft_sintel.py --device cuda
```

---

## 21. Next Stage

Once the clean SEA-RAFT baseline has been generated successfully, the resulting optical-flow predictions will serve as the baseline for the next stage of **DarkFlow-X**.

The later pipeline will introduce adverse illumination conditions and evaluate how optical-flow estimation degrades under low light, glare, saturation and other challenging conditions.
