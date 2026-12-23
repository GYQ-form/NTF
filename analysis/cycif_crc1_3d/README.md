# t-CyCIF 3D colorectal cancer atlas (CRC1)

Data: `mytrain/data/cycif_crc1_3d/` (single-cell feature tables from 25 t-CyCIF sections of the CRC1 specimen from Lin et al., Cell 2023; see the README in the data directory for details).

## Files

### Data processing and visualization

| File | Description |
|---|---|
| `preprocess_cycif_crc1.py` | Preprocessing: combines 25 feature-table ZIP archives into `mytrain/data/cycif_crc1_3d/processed/cycif_crc1.h5ad` (X = raw intensities of 24 markers as float32; obs = slice_id/slice/AREA/CIRC; `obsm['spatial']` = (Xt, Yt, z_um) in pixels + µm; `obsm['spatial_um']` = all three axes in µm, with x/y converted using the official OME-TIFF metadata value of 0.65 µm/pixel and z calculated from section number × thickness: 5 µm through section #84 and 4 µm from section #85 onward). Identical to `mytrain/scripts/preprocess_cycif_crc1.py`. |
| `annotate_cycif_crc1.py` | Two-level cell annotation: initial GMM classification using 16 cell-typing markers plus manually adjusted histogram gates (log1p), followed by hierarchical Boolean rules from Lin et al. Table S4 to assign `cell_type` (21 classes) and `cell_type_main` (9 broad functional classes for niche-level analysis); writes both annotations back to the h5ad file above. |
| `run_maps_alignment.py` | Inter-section x/y registration: uses MAPS ([dbjzs/MAPS](https://github.com/dbjzs/MAPS), cloned locally under `mytrain/software/MAPS` and installed in the ntf environment with `pip install --no-deps -e .`) for sequential rigid alignment of all 25 sections (epochs=1000, sample_size=20000, enable_scale=False, seed=2026, GPU 6). Input is `spatial_um` (µm) split by section; output is `obsm['spatial_aligned_um']` (aligned x/y, unchanged z), written back to `cycif_crc1.h5ad`. Intermediate files are stored under `mytrain/data/cycif_crc1_3d/processed/alignment/` (per-section exports, aligned NPY files, and the `alignment_check.png` comparison). |
| `cycif_crc_viewer.py` | Interactive 3D viewer (Dash, default port 8055), identical to `mytrain/scripts/cycif_crc_viewer.py`. The coordinate selector defaults to `spatial_aligned_um` (after MAPS registration) and can switch to the unregistered `spatial_um`/`spatial`. After annotation, use `--obs-cols slice cell_type cell_type_main` for annotation-based coloring. Categorical colors match the 2D cell/niche-typing maps (tab20+tab20b+tab20c, classes mapped in lexicographic order since 2026-10-19). See `analysis/3D_view.md` for usage. |

### Benchmark (v1 = unregistered coordinates; v2 = MAPS-registered coordinates; **use v2**)

| File | Description |
|---|---|
| `prepare_cycif_crc1_benchmark.py` | Builds the benchmark h5ad (all 12.76 million cells: X = normalize_total+log1p, with five holdout split columns). Use `--coord-key spatial_um` (default, v1) or `spatial_aligned_um` (v2); also supports `--in-path/--out-path/--qc-dir`. |
| `run_ntf_cycif.sh` | Runs NTF for all five scenarios (key configuration: `--no_dropout --single_precision --weight_decay 0`; see §5.1 of the v1 experiment record for the rationale). Environment variables override `GPU`/`H5AD`/`RES_BASE`/`EXP` (defaults reproduce v1). |
| `run_maps_alignment.py` | See "Data processing and visualization" above. |
| `run_feast_scaling_cycif.py` / `feast_scaling_extrapolate.py` | Quantitative evidence that SpatialZ/FEAST is infeasible: measured FEAST scaling on 2k–20k cells per section and extrapolation to the full dataset (1.04 TB OT matrix per section pair). |
| `eval_recon_metrics_deepstarmap.py` | Unified reconstruction metrics (Pearson/Spearman/RMSE/3D SSIM; parameterized version copied from deep_starmap_brain, using `--dataset cycif_crc1` for v1 or `cycif_crc1_aligned` for v2). |
| `run_svg_benchmark_deepstarmap.py` | SVG conservation evaluation (Moran's I correlation + Top-K Jaccard; parameterized version from the same source). |
| `eval_celltyping_cycif.py` | Cell-typing evaluation (pred_cell_type vs cell_type, ARI/NMI/FMI + spatial maps; NTF only). |
| `eval_nichetyping_cycif.py` | Niche-level evaluation (pred_cell_type_main vs cell_type_main plus cosine/JS/frequency distributions for 21-class composition fidelity; adapted from the weMERFISH version). |
| `knn_transfer_ceiling_cycif.py` | Direct kNN(15) transfer ceiling (mean expression Pearson + cell_type_main label-transfer ARI on the senario1 test set), providing reference values for reconstruction/annotation metrics; v1 = 0.234/0.192, v2 = 0.389/0.368. |
| `build_manifest_efficiency_cycif.py` | Manifest and efficiency summary (training + inference time only). |
| `summarize_cycif_crc1_benchmark.py` | Combines CSV files from one version directory into an Excel workbook (`--exp-dir .../v2`). |
| `cycifcrc_bm.R` | All statistical plots (ggplot classic-style SVG; run in a version directory with the monocle3-r environment). |
| `plot_per_scenario_ntf_only.R` | Per-scenario combined plots from the updated v2/refine summary (NTF only: Reconstruction/SVG conservation/Niche typing in three purple shades, adaptive y-axis limits; run `Rscript refine/plot_per_scenario_ntf_only.R` in the v2 directory, 2026-10-19). |

## Reproduction

```bash
source /home/gongyuqiao/miniconda3/etc/profile.d/conda.sh && conda activate ntf
cd /home/gongyuqiao/ur_annotation/NTF
python mytrain/scripts/preprocess_cycif_crc1.py           # Build h5ad (~1.2 GB; 12,758,141 cells × 24 markers)
python mytrain/scripts/annotate_cycif_crc1.py             # Two-level annotation
python mytrain/data/cycif_crc1_3d/processed/alignment/run_maps_alignment.py  # MAPS registration → obsm['spatial_aligned_um']
python mytrain/scripts/prepare_cycif_crc1_benchmark.py \
  --coord-key spatial_aligned_um \
  --out-path mytrain/data/cycif_crc1_3d/processed/cycif_crc1_bm_aligned.h5ad \
  --qc-dir mytrain/revision/experiment/cycif_crc1_benchmark/v2   # v2 benchmark data (registered coordinates; default parameters reproduce v1)
GPU=6 H5AD=mytrain/data/cycif_crc1_3d/processed/cycif_crc1_bm_aligned.h5ad \
RES_BASE=mytrain/res/cycif_crc1_aligned \
EXP=mytrain/revision/experiment/cycif_crc1_benchmark/v2 \
bash mytrain/scripts/run_ntf_cycif.sh 20000               # NTF, five scenarios (v2)
python mytrain/scripts/cycif_crc_viewer.py                # 3D viewer, http://<host>:8055
```
