# Neural Transcriptomic Field (NTF)

NTF is a deep learning framework for reconstructing continuous 3D gene expression fields from sparse spatial transcriptomics data. It uses a hash-grid-based implicit neural representation (INR) to model gene expression as a continuous function of 3D coordinates, enabling high-resolution reconstruction across multiple tissue sections.

## Model Architecture

![NTF Model Architecture](https://github.com/user-attachments/assets/99e34cce-9b46-4e1c-b5e0-a0c9c49bdd0b)

The NTF model consists of the following key components:

- **Hash Grid Encoding**: Multi-resolution hash grid that encodes 3D spatial coordinates into compact feature vectors.
- **Expression Network (GeneINR)**: An MLP that maps encoded features to gene expression values using a softplus activation.
- **Dropout Network**: An auxiliary MLP that predicts dropout probabilities to handle zero-inflation in spatial transcriptomics data.
- **Slice Embedding**: Learnable embeddings for each tissue section to capture section-specific effects.
- **Variance Network**: Predicts per-pixel uncertainty (variance) for probabilistic modeling.
- **Bias Network** (optional): Predicts section-level bias corrections.

## Installation

Install [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn):

```bash
pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
```

Then install NTF:

```bash
pip install -e .
```

## Requirements

NTF is not tied to a specific operating system; the current release has been tested on Linux. For GPU execution, a CUDA-capable GPU with more than 10 GB of VRAM is sufficient for most applications.

See `requirements.txt` for the full list of dependencies. Key dependencies:

- `torch`
- `anndata`
- `scipy`
- `tqdm`
- `tensorboard`

## Usage

### Python API

```python
import anndata
import numpy as np
import torch
from NTF import train, sample_points
from NTF.config import add_shared_args, process_args

# Load your spatial transcriptomics data (AnnData format)
adata = anndata.read_h5ad("your_data.h5ad")
adata.obsm['spatial'] = adata.obsm['spatial'].astype(np.float32)

# Parse and process arguments
parser = add_shared_args()
args = parser.parse_args([
    "--input_data", "your_data.h5ad",
    "--output_dir", "./output",
    "--slice_id", "slice_id",   # obs column with section labels
])
args = process_args(args)

# Compute spatial scaling factor (normalises coordinates to [0, 1] range)
raw_bbox_size = (adata.obsm['spatial'].max(0) - adata.obsm['spatial'].min(0)).max()
spatial_scaling = 1.0 / raw_bbox_size if raw_bbox_size > 0 else 1.0
adata.obsm['spatial'] *= spatial_scaling

# Train the model
model = train(adata, args)

# Sample gene expression at new 3D coordinates (apply the same scaling)
xyz_raw = np.array([[x, y, z], ...], dtype=np.float32)
xyz_scaled = torch.from_numpy(xyz_raw * spatial_scaling).to(args.device)
output = sample_points(model.inr, xyz_scaled)
expression = output["expression"]  # shape: [N, n_genes]
```

When the dropout network is enabled, `sample_points` uses `output_mode="detection_weighted"` by default, multiplying the raw expression by `1 - dropout_prob`. This retains continuous expression estimates instead of discarding predictions with a hard threshold. The raw field and the original hard-mask behavior remain available:

```python
raw = sample_points(model.inr, xyz_scaled, output_mode="raw")["expression"]
masked = sample_points(model.inr, xyz_scaled, output_mode="mask")["expression"]
# Default: output["expression"] = raw * (1 - output["dropout_prob"])
```

If dropout is disabled with `--no_dropout`, all output modes return the unweighted expression. To reproduce the paper release's inference behavior, explicitly select `output_mode="mask"`.

### Optional cell-type annotation (`--cat_keys`)

If `--cat_keys` is provided during training (e.g. `--cat_keys cell_type leiden`), NTF builds a label annotator on the training coordinates. The annotator is attached to the trained model (`model.inr.annotator`), saved to `output_dir/label_annotator.pkl`, and `sample_points()` then returns an additional `output["labels"]` dict mapping each categorical key to the predicted labels for the query coordinates:

```python
args = parser.parse_args([..., "--cat_keys", "cell_type"])
model = train(adata, args)
output = sample_points(model.inr, xyz_scaled)
labels = output["labels"]["cell_type"]  # predicted label per query point
```

### Frequently Used Command-line Arguments

| Argument | Default | Description |
|---|---|---|
| `--input_data` / `-i` | required | Path to `.h5ad` input file |
| `--output_dir` / `-o` | required | Directory to save results |
| `--slice_id` | required | `adata.obs` column for slice IDs |
| `--n_iter` | 20000 | Total training iterations |
| `--batch_size` | 8192 | Batch size |
| `--learning_rate` | 1e-4 | Learning rate |
| `--weight_decay` | 0 | Coupled Adam L2 weight decay; 0 disables it (recommended default) |
| `--width` | 64 | MLP layer width |
| `--depth` | 1 | MLP depth |
| `--no_dropout` |  | Disable dropout prediction network (Only used with dense data) |
| `--cat_keys` | `[]` | Categorical `adata.obs` columns (e.g. cell types) to annotate at query points |

## Input Data Format

The model expects an `AnnData` object with:

- `adata.X`: Gene expression matrix (cells × genes), can be sparse
- `adata.obsm['spatial']`: 3D spatial coordinates (cells × 3)
- `adata.obs[slice_id]`: Section/slice identifier column

## Tutorials

The [`tutorial/`](tutorial/) directory contains two executed Jupyter notebooks with saved metrics and figures. Each notebook includes its input-data download link and runs the complete workflow. Both tutorials train from scratch using the current defaults (`weight_decay=0` and detection-weighted inference); their saved outputs are generated by those runs rather than loaded checkpoints.

| Notebook | What it demonstrates |
|---|---|
| [1. Sparse 2D sections to a high-resolution 3D field](tutorial/01_simulation_reconstruction.ipynb) | Build sparse, mixed-resolution input from the mouse-brain simulation, train NTF, reconstruct all 1,975,530 original coordinates, and evaluate the 100-gene reconstruction with 2D visualizations. |
| [2. weMERFISH scenarios, quantitative metrics and niche heterogeneity](tutorial/02_wemerfish_scenarios.ipynb) | Train and evaluate five models on real zebrafish-embryo data, covering interleaved-section interpolation, a contiguous middle gap, boundary extrapolation, expression metrics, cell typing, and niche composition. |

## Scripts

The `scripts/` directory provides ready-to-use command-line tools built on top of the NTF library. If you already have an `.h5ad` file, use the diagrams below to choose the right tool. Click any diagram for detailed arguments, examples, and outputs.

| Script workflow | Script workflow |
|---|---|
| [![Evaluate reconstruction with train_and_eval.py](figures/train_and_eval.jpg)](scripts/README.md#train_and_evalpy) | [![Fill a convex tissue volume with generate_hires_convex.py](figures/generate_hires_convex.jpg)](scripts/README.md#generate_hires_convexpy) |
| **Held-out evaluation**: [`train_and_eval.py`](scripts/train_and_eval.py)<br>Train an NTF model and evaluate reconstruction quality on a held-out test set. Supports both random and label-based train/test splitting. | **Convex tissue shapes**: [`generate_hires_convex.py`](scripts/generate_hires_convex.py)<br>Train a model and generate a high-resolution point cloud by sampling new coordinates inside the convex hull of the original tissue. |
| [![Fill an irregular tissue volume with generate_hires_distfield.py](figures/generate_hires_distfield.jpg)](scripts/README.md#generate_hires_distfieldpy) | [![Prepare a tissue for virtual sectioning with sectioning_data_prepare.py](figures/sectioning_data_prepare.jpg)](scripts/README.md#sectioning_data_preparepy) |
| **Non-convex or complex shapes**: [`generate_hires_distfield.py`](scripts/generate_hires_distfield.py)<br>Train a model and generate a high-resolution point cloud by sampling within a KD-Tree distance-field boundary, suitable for non-convex tissue shapes. | **Virtual sectioning, step 1**: [`sectioning_data_prepare.py`](scripts/sectioning_data_prepare.py)<br>Train a model and pre-compute all assets (mesh, metadata) required by the interactive sectioning app. |
| [![Cut and export a virtual section with sectioning_app.py](figures/sectioning_app.jpg)](scripts/README.md#sectioning_apppy) | [![Explore cells and genes in 3D with 3D_visulization.py](figures/3D_visulization.jpg)](scripts/README.md#3d_visulizationpy) |
| **Virtual sectioning, step 2**: [`sectioning_app.py`](scripts/sectioning_app.py)<br>Interactive Dash web app for in-silico virtual sectioning: define a cutting plane, run inference, and visualise gene expression or cell-type annotations on the 2D slice. | **Interactive 3D exploration**: [`3D_visulization.py`](scripts/3D_visulization.py)<br>Interactive Dash web app for exploring `.h5ad` data in 3D: visualise categorical variables or multi-gene expression with filtering and adaptive opacity controls. |

See [`scripts/README.md`](scripts/README.md) for detailed usage instructions and argument descriptions.

## Analysis

The [`analysis/`](analysis/) directory contains scripts for reproducing the experiments and analyses presented in the paper and its revision; see [`analysis/README.md`](analysis/README.md) for details.
