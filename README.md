## MeowCat

A deep learning framework for cell-type annotation in histopathology H&E images, using spatially-registered omics data as training supervision. Accept any omics and any spatial resolution.

<img width="960" height="574" alt="meowcat_hero" src="https://github.com/user-attachments/assets/acd0c5e9-8fd9-4bd6-bef3-03b512e9d386" />


<img width="5627" height="4301" alt="figure1_github" src="https://github.com/user-attachments/assets/5bf5b12c-95a9-4359-9b9e-abd1a5a1319a" />



For detailed usage instructions and various applications of MeowCat, you can also check [MeowCat Documentation](https://meowcat.readthedocs.io/)

Datasets for demo usage can be downloaded in: [10.5281/zenodo.20337757
        
        ](https://zenodo.org/records/20337757) and [10.5281/zenodo.20337288
        
        ](https://zenodo.org/records/20337288).

Trained weights for lung cancer, Kidney, GBM and atherosclerosis can be downloaded in: https://huggingface.co/liranmao/MeowCat-Models. MeowCat predicted single-cell-resolution spatial cell type predictions for the TCGA LUAD and CPTAC LUAD are available at https://huggingface.co/datasets/liranmao/meowcat-predictions. 


One line demo run after you have set up the environment:
```bash
conda activate he_anno
bash ./examples/00_quick_demo/run_quick_demo.sh > run_log.txt 2>&1 &
```


## Table of Contents
1. [Examples](#examples)
2. [Installation](#installation)
3. [Repository Layout](#repository-layout)
4. [Data Requirements](#data-requirements)
5. [Pipeline Walkthrough](#pipeline-walkthrough)
6. [Inference on New H&E Images](#inference-on-new-he-images)
7. [Config Reference](#config-reference)
8. [Training Paradigms](#training-paradigms)
9. [AI Tools](#ai-tools)


## Examples

See the [`examples/`](examples/) folder for seven ready-to-run test cases. Each contains a `config.yaml` and a `run.sh`. See [`examples/README.md`](examples/README.md) for details.

| Folder | Training data | Training paradigm |
|--------|--------------|-------------------|
| [`01_visium_only/`](examples/01_visium_only/) | 1 Visium sample | Recon → Visium MSE |
| [`02_xenium_only/`](examples/02_xenium_only/) | 1 Xenium sample | Recon → Xenium CE |
| [`03_visium_xenium_single/`](examples/03_visium_xenium_single/) | 1 Visium + 1 Xenium | Recon → Visium → Xenium (3-phase) |
| [`04_multi_visium/`](examples/04_multi_visium/) | Multiple Visium samples | Multi-sample Visium MSE with CDAN |
| [`04_multi_xenium/`](examples/04_multi_xenium/) | Multiple Xenium samples | Multi-sample Xenium CE with CDAN |
| [`05_multi_visium_xenium/`](examples/05_multi_visium_xenium/) | 2 Visium + 2 Xenium | Multi-sample 3-phase with CDAN |
| [`06_predict_new_sample/`](examples/06_predict_new_sample/) | New H&E images | Inference using trained model |


## Installation

Create the conda env from the YAML file in `env/`:

```bash
conda env create -f env/MeowCat_env.yml
```

If conda cannot solve the env from the whole package list, please do the following:

```bash
conda env create -f env/he_anno_minimal.yml
# after it finishes:
conda activate he_anno
pip install --upgrade pip
pip install --only-binary=:all: -r env/he_anno_requirements.txt
```

### Installing the MeowCat CLI

After creating the `he_anno` environment, install MeowCat in editable mode:

```bash
conda activate he_anno
cd MeowCat
pip install -e .
```

This makes the `meowcat` command available.

### UNI Model Weights

MeowCat uses the [UNI ViT-Large](https://huggingface.co/MahmoodLab/UNI) foundation model for histology patch embeddings. You must download the pretrained weights separately and specify the path in your config YAML under `preprocess.uni_weights`.

### Quick Verification

```bash
# Verify the CLI is installed
conda activate he_anno
meowcat --help

# Dry-run a config to check paths without executing
meowcat run-all --config config/my_run.yaml --dry-run
```


## Repository Layout

```
MeowCat/
├── config/
│   ├── default.yaml                 <- all paths & hyperparameters (copy & edit per experiment)
│   └── visualization_cmap.json      <- default cell-type color map
├── meowcat/
│   ├── cli.py                       <- unified CLI entry point
│   ├── config.py                    <- YAML -> dataclass loader
│   ├── pipeline.py                  <- subprocess command builders
│   ├── Preprocess/                  <- Steps 1-3: RCTD, resolution check, feature extraction
│   └── Train_predict/               <- Steps 5-7: training, prediction, visualization
├── examples/                        <- runnable test cases (see Examples section)
├── tests/
└── pyproject.toml
```

## Data Requirements

### User-provided inputs (per sample)

```
<data_root>/<SAMPLE>/
├── he_raw.<tif|svs|jpg>           <- raw H&E image
│
│   -- Visium-specific --
├── filtered_feature_bc_matrix/    <- 10x Space Ranger output
├── spatial/                       <- scalefactors_json.json + tissue_positions_list.csv
│
│   -- Xenium-specific --
├── xenium_raw/                    <- 10x Xenium output (cell_feature_matrix.h5, cells.parquet)
├── adata_cellbin_HistoSweep.h5ad  <- cell-bin AnnData with bin-to-pixel location mapping
│                                     (from external HistoSweep alignment)
└── annotation.csv                 <- cell-type annotations (columns: cell_id, cell_state)
```


#### How to prepare `adata_cellbin_HistoSweep.h5ad`

This file bridges the H&E image space and the Xenium DAPI space. It is derived from `single_super_emb.h5ad` (generated by `meowcat preprocess`) via an external H&E-to-DAPI alignment step.

The reason why we need this is that `meowcat preprocess` produces `single_super_emb.h5ad`, which contains UNI histology features for each superpixel with `.obsm['spatial']` coordinates in **H&E image pixel space**. Xenium cell coordinates (from `cells.parquet`) are in **DAPI pixel space**. To map superpixel features to Xenium cells, the two coordinate systems must be aligned.

**Steps to create `adata_cellbin_HistoSweep.h5ad`:**

1. Run `meowcat preprocess` to generate `single_super_emb.h5ad` (superpixel embeddings in H&E space).
2. Align the H&E image to the Xenium DAPI image. You should do a coordinate transformation from H&E pixel space to DAPI pixel space.
3. Apply the transformation to each superpixel's `.obsm['spatial']` coordinates, converting them from H&E space to DAPI space.
4. Save the result as `adata_cellbin_HistoSweep.h5ad` with the transformed coordinates stored in `.obsm['transformed_pxl_loc_in_morphology']`.
5. Optionally, add histology features from `single_super_emb.hoad` to   `.obsm['histology_2048']` in `adata_cellbin_HistoSweep.h5ad`. If absent, the pipeline automatically loads and merges them from `single_super_emb.h5ad` using matched `.obs_names`.

Here is required structure for this `adata_cellbin_HistoSweep.h5ad` data: 
| Slot | Shape | Description |
|------|-------|-------------|
| `.obs_names` | `(n_bins,)` | Superpixel/bin IDs — **must match** `single_super_emb.h5ad` `.obs_names` |
| `.X` | `(n_bins, n_genes)` | Gene expression matrix for bins |
| `.obsm['transformed_pxl_loc_in_morphology']` | `(n_bins, 2)` | Superpixel XY coordinates transformed into **DAPI pixel space** |
| `.obsm['histology_2048']` *(optional)* | `(n_bins, 2048)` | UNI histology features from `single_super_emb.h5ad`. If absent, the pipeline automatically loads and merges them from `single_super_emb.h5ad` using matched `.obs_names`. |

### Generated by the pipeline (do NOT create manually)

```
<data_root>/<SAMPLE>/
├── pixel-size-raw.txt       <- raw MPP from image metadata     (Step 3: get_pixel_size.py)
├── pixel-size.txt           <- target MPP                      (Step 3: prepare_visium_inputs.py)
├── embeddings-hist.pickle   <- UNI features [H, W, C]          (Step 3.5: prepare-visium / prepare-xenium)
├── mask/
│   ├── mask.png             <- tissue mask (full resolution)    (Step 3: RunHistoSweep.py)
│   └── mask-small.png       <- tissue mask (downsampled)        (Step 3: RunHistoSweep.py)
│
│   -- Visium only (generated from spatial/ and RCTD output) ----
├── deconvolution_rctd/
│   └── major_prop.csv       <- RCTD cell-type proportions       (Step 1: RCTD_deconvolution.R)
├── anno-names.txt           <- cell-type names from RCTD cols   (Step 3: prepare_visium_inputs.py)
├── anno_matrix.tsv          <- spot × cell-type proportions     (Step 3: prepare_visium_inputs.py)
├── locs.tsv                 <- spot coords (processed pixels)   (Step 3: prepare_visium_inputs.py)
├── locs-raw.tsv             <- spot coords (raw pixels)         (Step 3: prepare_visium_inputs.py)
├── radius.txt               <- spot radius (processed pixels)   (Step 3: prepare_visium_inputs.py)
├── radius-raw.txt           <- spot radius (raw pixels)         (Step 3: prepare_visium_inputs.py)
│
│   -- Xenium only (generated by prepare-xenium-batches) --------
├── single_super_emb.h5ad                  <- UNI histology features  (Step 3: UNI_fuse_features.py)
├── Xenium_adata_cellbin_analysis_qv20.h5ad <- cellbin + histology_2048 (Step 4)
├── Xenium_adata_cell.h5ad                 <- cell data + annotations   (Step 4)
├── anno-names.txt                         <- copied from xenium.anno_names_path (Step 4)
└── alignment_visualization.png            <- QC overlay cells vs bins  (Step 4)
```

### Batch files (written by Step 4, consumed by Step 5)

```
<batches_dir>/
├── batch_vis_000_x.npy   [N, T, C] float16  -- Visium spot tokens
├── batch_vis_000_y.npy   [N, K]    float32  -- soft proportions from RCTD
├── batch_vis_000_d.npy   [N]       int64    -- domain IDs
├── batch_xen_000_x.npy   [N, T, C] float16  -- Xenium cell tokens
├── batch_xen_000_y.npy   [N, K]    float32  -- one-hot hard labels
└── batch_xen_000_d.npy   [N]       int64    -- domain IDs
```

The `vis` / `xen` prefix in the filename is **how the training script distinguishes Visium from Xenium**.
Files named `batch_vis_*` receive MSE loss; files named `batch_xen_*` receive cross-entropy loss.

## Pipeline Walkthrough

All steps are driven by a single config YAML. Copy and edit `config/default.yaml` for each experiment:

```bash
cp config/default.yaml config/my_run.yaml
# edit project.data_root, project.out_root, preprocess.uni_weights, etc.
```

Use `--dry-run` to preview commands without executing:

```bash
meowcat <step> --config config/my_run.yaml --dry-run
```

### Step 1 — RCTD Deconvolution

*Visium only.* Decomposes spot-level gene expression into cell-type proportions using RCTD.

```bash
# activate he_anno, then:
meowcat rctd --config config/my_run.yaml
```

Set `rctd.reference_rds` to your single-cell reference. Optionally use `rctd.group_column` and `rctd.groups` for per-group references.

### Step 2 — Resolution Check

Audits image resolution (MPP) across samples.

```bash
# activate he_anno, then:
meowcat check-resolution --config config/my_run.yaml
```

If auto-detection fails, set `preprocess.pixel_size_raw` in your config to the known MPP value.

### Step 3 — Image Preprocessing

**Data-agnostic** — works identically for both Visium and Xenium samples. Rescales images, generates tissue masks, extracts UNI ViT-Large features, and fuses them into `single_super_emb.h5ad`.

```bash
# activate he_anno, then:
meowcat preprocess --config config/my_run.yaml

# process specific samples:
meowcat preprocess --config config/my_run.yaml --samples GBM001,GBM002
```

> **Mixed Visium + Xenium setups:** Leave `preprocess.pixel_size_raw: null` (default) so MPP is auto-detected per sample. To manually set MPP for a specific sample, create a `pixel-size-raw.txt` file in that sample's folder.

### Step 3.5 — Embeddings & Visium Metadata Preparation

Both commands convert each sample's `single_super_emb.h5ad` into the dense `embeddings-hist.pickle` / `.npy` grid (`[H, W, C]`) that prediction consumes. They are split by modality so each only touches its own samples:

- **`prepare-visium`** *(Visium samples only)* — embeddings-hist **plus** Visium-specific metadata (`anno-names.txt`, `anno_matrix.tsv`, `locs.tsv`, `radius.txt`) derived from RCTD output and spatial positions.
- **`prepare-xenium`** *(Xenium samples only)* — embeddings-hist conversion only (Xenium cell-type labels come from `prepare-xenium-batches`).

```bash
# activate he_anno, then:
meowcat prepare-visium --config config/my_run.yaml   # VIS samples
meowcat prepare-xenium --config config/my_run.yaml   # XEN samples
```

> **Mixed Visium + Xenium projects:** run **both** — `prepare-visium` handles only Visium samples, so Xenium samples need `prepare-xenium` to get their `embeddings-hist` grid for prediction.

### Step 4a — Visium Batch Preparation

Tokenizes Visium spots, applies coreset subsampling, and writes `.npy` batch files.

```bash
# activate he_anno, then:
meowcat prepare-visium-batches --config config/my_run.yaml
```

### Step 4b — Xenium Batch Preparation

Tokenizes Xenium cells, merges UNI histology features, applies coreset subsampling, and writes `.npy` batch files. Requires `single_super_emb.h5ad` from Step 3.

```bash
# activate he_anno, then:
meowcat prepare-xenium-batches --config config/my_run.yaml
```

### Step 5 — Training

```bash
# activate he_anno, then:
meowcat train --config config/my_run.yaml
```

The training script auto-detects data types from batch filenames:
- Only `batch_vis_*` → Visium-only (MSE loss)
- Only `batch_xen_*` → Xenium-only (CE loss)
- Both + `sequential_training: true` → 3-phase training (recommended)

See [Training Paradigms](#training-paradigms) for config details.

### Step 6 — Prediction & Visualization

```bash
# activate he_anno, then:
meowcat preprocess --config config/my_run.yaml --samples P_new1,P_new2
meowcat predict   --config config/my_run.yaml --samples P_new1,P_new2
meowcat visualize --config config/my_run.yaml --samples P_new1,P_new2
```

`predict` ensembles all `n_states` checkpoints and saves per-pixel cell-type probabilities. `visualize` generates cell-type maps and intensity maps in `<out_root>/<SAMPLE>/`.

**Custom color maps:** Set `visualize.cmap_json` to a JSON file mapping cell-type names to hex colors. Cell types not listed fall back to `tab20`.

### Step 7 — Slide Wrap

Assembles results into a PowerPoint deck.

```bash
# activate he_anno, then:
meowcat slide --config config/my_run.yaml
```

## Inference on New H&E Images

Use `meowcat infer` to predict cell types on new H&E images in a single command:

```bash
meowcat infer --config inference.yaml
meowcat infer --config inference.yaml --samples HE001,HE002
meowcat infer --config inference.yaml --start-from 6   # skip preprocessing
meowcat infer --config inference.yaml --dry-run
```

Inference config example:

```yaml
inference:
  model_dir: /path/to/training/batches    # contains states/*/model.ckpt
  anno_names: /path/to/anno-names.txt

project:
  data_root: /path/to/new_samples
  out_root:  /path/to/output
  sample_pattern: "HE*"

preprocess:
  raw_flag: he_raw
  target_mpp: 0.5
  uni_weights: /path/to/uni_weights.bin

predict:
  n_states: 2
  device: cuda
```

See [`examples/06_predict_new_sample/`](examples/06_predict_new_sample/) for a complete example.

## Config Reference

All parameters live in `config/default.yaml`. Key options by section:

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `project` | `name` | `meowcat_run` | Experiment name (for logging) |
| `project` | `data_root` | — | Root folder with per-sample subfolders |
| `project` | `out_root` | — | Root for all outputs |
| `project` | `sample_pattern` | `VIS*` | Glob pattern to find sample dirs |
| `rctd` | `reference_rds` | — | Path to single-cell reference RDS (Seurat v5) |
| `rctd` | `cell_type_column` | `MainType` | Metadata column for cell-type labels |
| `rctd` | `group_column` | `""` | Metadata column for group subsetting (`""` = use all cells) |
| `rctd` | `groups` | `[]` | Groups of interest (inferred from folder names) |
| `rctd` | `max_cores` | `5` | Parallel cores for RCTD fitting |
| `rctd` | `doublet_mode` | `full` | RCTD doublet mode |
| `rctd` | `min_umi` | `10` | Minimum UMI for reference cells |
| `preprocess` | `raw_flag` | `he_raw` | Substring in raw image filename |
| `preprocess` | `target_mpp` | `0.5` | Target resolution (microns-per-pixel) |
| `preprocess` | `pixel_size_raw` | `null` | Manual MPP override (`null` = auto-detect from image metadata) |
| `preprocess` | `pad` | `224` | Padding multiple for rescaled image |
| `preprocess` | `uni_weights` | — | Path to UNI ViT-Large `.bin` weights |
| `preprocess` | `fusion_mode` | `single` | Feature fusion: `single` or `multi` |
| `batches` | `out_dir` | — | Where batch `.npy` files are written (shared by Visium and Xenium) |
| `visium` | `include_only` | `null` | Sample names to include (`null` = all matching pattern) |
| `visium` | `exclude_set` | `[]` | Sample names to skip |
| `visium` | `domain_map_tsv` | `null` | TSV mapping sample names to domain strings |
| `visium` | `fixed_radius` | `null` | Override spot radius (`null` = from `radius.txt`) |
| `visium` | `keep_frac` | `0.25` | Coreset fraction of spots to keep |
| `visium` | `strategy` | `stratified` | Coreset strategy: `stratified` or `kcenter` |
| `xenium` | `anno_names_path` | — | Path to shared `anno-names.txt` (cell-type list must match Visium) |
| `xenium` | `dapi_pixel_size_raw` | `0.2125` | Xenium DAPI coordinate-to-pixel conversion factor |
| `xenium` | `keep_frac` | `null` | Fraction of valid cells to keep (`null` = use Visium batch_size or all) |
| `train` | `n_states` | `2` | Independent model replicas (ensemble) |
| `train` | `two_stage` | `true` | Phase 0 reconstruction pretraining |
| `train` | `epochs1` | `15` | Reconstruction epochs |
| `train` | `sequential_training` | `true` | Sequential Visium → Xenium training |
| `train` | `visium_epochs` | `100` | Visium phase epochs |
| `train` | `xenium_epochs` | `100` | Xenium phase epochs |
| `train` | `freeze_encoder_n` | `2` | Encoder layers frozen at phase transitions |
| `train` | `xenium_weight` | `0.01` | Relative CE loss weight |
| `train` | `adv_lambda` | `0` | CDAN adversarial weight (`0` = disabled) |
| `train` | `monitor_metric` | `val_weak_mse` | Metric for best-checkpoint selection |
| `predict` | `n_states` | `2` | Checkpoints to ensemble at inference |
| `predict` | `tokens_per_chunk` | `70000` | GPU chunk size (reduce if OOM) |
| `predict` | `chunks_per_batch` | `2` | Chunks batched per forward pass |
| `visualize` | `n_clusters` | `6` | KMeans clusters for latent map |
| `visualize` | `p_lo` / `p_hi` | `5` / `95` | Percentile clipping for intensity maps |
| `visualize` | `cmap_json` | `null` | Custom cell-type color map JSON (`null` = bundled default) |
| `slide` | `pptx` | `results.pptx` | Output PowerPoint filename |

## Training Paradigms

### Visium only (soft labels, MSE)

```yaml
train:
  two_stage: true
  epochs1: 15
  sequential_training: false
  visium_epochs: 100
  xenium_epochs: 0
```

### Xenium only (hard labels, cross-entropy)

```yaml
train:
  two_stage: true
  epochs1: 15
  sequential_training: false
  visium_epochs: 0
  xenium_epochs: 100
```

### Multi-resolution: Visium then Xenium (recommended)

3-phase sequential training: reconstruction pretraining → Visium MSE → Xenium CE fine-tuning.

```yaml
train:
  two_stage: true
  epochs1: 15
  sequential_training: true
  visium_epochs: 100
  xenium_epochs: 100
  freeze_encoder_n: 2
  xenium_weight: 0.01
```

When `adv_lambda > 0`, CDAN domain adaptation is enabled with a sigmoid ramp schedule.

## AI Tools

We provide ready-made resources in [`agent_helpers/`](agent_helpers/) so that AI agents such as **Claude** and **Codex** can understand and use MeowCat quickly — generating configs, validating data layouts, and running the pipeline with minimal manual setup.

| File | Purpose |
|------|---------|
| [`CLAUDE.md`](agent_helpers/CLAUDE.md) | Project context for Claude Code (copy to repo root to activate) |
| [`meowcat-setup.md`](agent_helpers/meowcat-setup.md) | `/meowcat-setup` skill — interactive config generator |
| [`meowcat-check.md`](agent_helpers/meowcat-check.md) | `/meowcat-check` skill — validates data layout before running |
| [`config_scaffold_prompt.md`](agent_helpers/config_scaffold_prompt.md) | Copy-paste prompt for any AI assistant |

**Claude Code users:** open the repo and run `/meowcat-setup` to generate a `config.yaml` for your dataset, or `/meowcat-check config/my_run.yaml` to validate your data layout before running the pipeline.

**Other AI agents (Codex, Cursor, etc.):** paste the prompt from `agent_helpers/config_scaffold_prompt.md` into your agent to generate a correct config.
