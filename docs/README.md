# DarkFlow-X Documentation & Results Archive

This directory serves as the centralized research, presentation, and data archive for **DarkFlow-X: Robust Optical Flow under Adverse Illumination**.

---

## Directory Structure

### 1. `research/`
Contains foundational research documents, mathematical specifications, and literature reviews:
* **`DarkFlow-X — Complete Technical Pipeline & Research Handoff.md`**: Exhaustive 3,900+ line technical handoff covering the entire mathematical formulation, design decisions, failure modes, and code walkthrough.
* **`DarkFlow-X Project Plan and Literature Review.pdf`**: The formal 36-page project specification and literature review comparing DarkFlow-X against modern optical-flow architectures (RAFT, SEA-RAFT, TartanAir, FlowFM, etc.).
* **`DarkFlow-X_Week1_Execution_Plan.md` & `.pdf`**: The original 7-day engineering sprint guide and collaborative breakdown.
* **`DarkFlow-X_v2_Changes.md`**: Architectural breakdown of the v2 changes (dilated residual blocks, zero-initialized residual head, and low-observability threshold gating).
* **`Pipeline.md`**: End-to-end execution guide for data generation, model training, and evaluation.

### 2. `presentation/`
Contains slides, briefs, and presentation materials:
* **`ACADEMIC_PRESENTATION_BRIEF.md`**: High-level academic summary for oral presentations and reviews.
* **`PRESENTATION_CONTENT_MASTER.md`**: Complete slide-by-slide script, speaker notes, and key takeaways.
* **`README_FOR_AI_AGENT.md`**: Executive briefing for future AI collaborators and contributors.

### 3. `results_and_data/`
Raw numerical data, logs, and aggregated benchmark tables:
* **`master_benchmark_summary.json` & `.csv`**: Complete numerical evaluation metrics (EPE, Fl-all, Regional EPE, AUSE, Uncertainty Contrast) across all baseline and DarkFlow-X runs.
* **`all_runs_summary.csv`**: Granular per-scene and per-severity evaluation logs.
* **`consolidated_benchmark_report.md`**: Formatted comparative Markdown report evaluating SEA-RAFT baseline vs. DarkFlow-X.
* **`official_publication_summary.csv` & `official_publication_report.md`**: Final headline statistics and paired bootstrap confidence intervals.

### 4. `publication_charts/`
Publication-grade visualizations and comparative plots:
* **`chart_01_ause_sparsification_curve.png`**: Area Under Sparsification Error curve proving calibrated uncertainty ranking.
* **`chart_02_severity_degradation_s1_s4.png`**: Error progression curve across increasing corruption severities ($S_1 \to S_4$).
* **`chart_03_uncertainty_contrast_by_regime.png`**: Uncertainty contrast ratio ($\rho_\sigma$) across observable vs. low-observability pixels.
* **`chart_04_outlier_fl_all_suppression.png`**: KITTI Fl-all outlier suppression rate comparing SEA-RAFT to DarkFlow-X.

### 5. `slide_figures/`
Pre-rendered 6-panel qualitative comparison figures for all held-out Sintel test scenes:
* `slide_figure_test_cave_2_1.png`
* `slide_figure_test_market_2_5.png`
* `slide_figure_test_mountain_1_4.png`
* `slide_figure_test_shaman_2_3.png`
* `slide_figure_test_sleeping_1_2.png`

Each figure visualizes: `[Frame 1 | Corrupted Pair | SEA-RAFT Flow | DarkFlow-X Flow | Ground Truth Flow | Error Heatmap]`.

### 6. `diagrams/`
Vector SVG and Mermaid diagram source files:
* System architecture flowcharts (`diagram_1.svg`, `diagram_2.svg`, `diagram_3.svg` and corresponding `.mmd` sources).
