# Flood interpretation in ungauged basins

Reproducibility workflow for *Evaluating the potential of machine learning for flood interpretation in ungauged basins*.

The study evaluates daily streamflow models across 531 CAMELS basins using ten-fold basin holdout. The flood diagnostics use a fixed subset of 370 basins and 46,440 observed flood peaks. The workflow covers LSTM training, expected gradients attribution, dynamic time warping clustering, physical refinement, event-based benchmark evaluation, spatial and temporal analysis, and frozen-state probing.

## Workflow stages

| Stage | Purpose |
| --- | --- |
| [01](analysis/stage01_peak_attribution) | Extract observed peaks and package model attributions |
| [02](analysis/stage02_dtw_clustering) | Fit the four-cluster DTW model |
| [03](analysis/stage03_flood_classification) | Merge clusters and refine flood labels using physical data |
| [04](analysis/stage04_physical_context) | Reconstruct daily physical context around flood peaks |
| [05](analysis/stage05_physical_benchmark) | Compute event-based physical labels and agreement |
| [06](analysis/stage06_spatial_evaluation) | Evaluate held-out basin performance and flood distributions |
| [07](analysis/stage07_temporal_trends) | Estimate frequency and peak streamflow trends |
| [08](analysis/stage08_state_probing) | Store scaler compatibility references for frozen-state probing |

## Quick reproduction

Use Python 3.9 or 3.10. Run the following commands from the repository root.

    python -m pip install -r requirements-analysis.txt
    python reproduce.py all

This regenerates the PUB performance, spatial, trend, and state-probe figures from archived results. It also recomputes the physical benchmark labels and agreement from eight archived event-level features. Use `--statistics-only` to skip rendering the multi-page trend comparison. Generated figures and reports are written to the local outputs directory. The physical-context event clouds require daily physical series and attribution arrays from the full workflow. Trend statistics and trailing 360-day series are regenerated from the shared event catalog.

## Full experiment

### 1. Prepare input data

- Obtain the CAMELS-US [hydrometeorological time series and attributes](https://ral.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-large-sample-studies-dataset-downloads). The training entry expects one merged CSV per eight-digit gauge ID. The merged header must contain `date`, `prcp` (mm/day), `tmean` (°C), `Q` (cfs), then the original 27 static attributes in consistent order, including `area_gages2` (km²). The packaged preprocessor takes these merged CSVs as input. Refer to [the data inventory](data/README.md) for derived tables and units.
- Obtain CAMELS-US daily physical reference series from [Caravan](https://zenodo.org/records/7540792). Supply precipitation, mean temperature, snow water equivalent and volumetric soil water for the upper three layers with the original Caravan field names. See the input columns in the physical analysis scripts.
- Use [folds.csv](folds.csv) and the [fixed 370-basin list](data/config/analysis_basins_370.csv). The two 15-year periods start on October 1, 1980 and October 1, 1995. Exchange their training and test roles within each fold. The regional training excludes target-basin streamflow.

### 2. Train, extract flood peaks and attribute predictions

    python -m pip install -r requirements-training.txt
    python prepare_lstm_data.py --camels-dir data/camels_merged --output-dir sourceData
    pwsh -NoProfile -File run_workflow.ps1 -RegionalOnly

Use the default regional and local training modes together when you also need checkpoints for the state probe. For individual stages, see [the driver](run_workflow.ps1) for CLI arguments and paths. Streamflow models use 365 retained input rows, 128 LSTM units, dropout 0.2 and the fixed epoch-30 checkpoint. Observed test-period flood peaks use percentile 95 within each basin, with a minimum of 15 calendar days between peaks. Expected gradients covers the final 180 retained rows while holding the earlier rows and static attributes fixed. The driver applies the 370-basin filter before the final regional four-cluster DTW fit and uses seed 20260919 with three initializations, 20 clustering iterations and 15 barycenter iterations.

### 3. Construct and analyze the three flood types

The next command packages the locally generated DTW outputs and prepares the merged labels. The ZIP contains `formal/regional/k04/assignments.csv` and `formal/regional/k04/model.joblib` at those relative paths. The scripts below pass event tables and output directories explicitly. If regional and local models were run together, supply the corresponding all-fold output directory. Use the final four-cluster fit.

    python prepare_classification.py analysis/stage02_dtw_clustering/outputs_regional_all10folds_k4 --output-dir outputs
    python analysis/stage03_flood_classification/screen_mixed_swe_events.py --caravan-dir data/caravan --assignments outputs/merged_k3_event_assignments.csv --output-dir outputs/swe
    python analysis/stage03_flood_classification/classify_remaining_mixed_events.py --caravan-dir data/caravan --swe-events outputs/swe/mixed_events_swe_screening.csv --output-dir outputs/mixed
    python analysis/stage03_flood_classification/plot_process_reclassified_event_clouds.py --clustering-results outputs/dtw.zip --swe-results outputs/swe --remaining-results outputs/mixed --output-dir outputs/classified

The physical-context workflow is in [stage04_physical_context](analysis/stage04_physical_context). Run the 60-row builder, the daily SWE replacement, and the 720-calendar-day renderer in that order:

    python analysis/stage04_physical_context/plot_physical_context.py --assignments outputs/classified/process_reclassified_event_assignments.csv --clustering-results outputs/dtw.zip --caravan-dir data/caravan --output-dir outputs/physical_60
    python analysis/stage04_physical_context/build_daily_swe_context_v5.py --assignments outputs/classified/process_reclassified_event_assignments.csv --old-output-dir outputs/physical_60 --caravan-dir data/caravan --output-dir outputs/physical_daily_swe
    python analysis/stage04_physical_context/plot_physical_context_720d.py --assignments outputs/classified/process_reclassified_event_assignments.csv --input-dir outputs/physical_daily_swe --caravan-dir data/caravan --output-dir outputs/physical_context

The independent event benchmark is adapted from [Zhang et al. (2022)](https://doi.org/10.1038/s41558-022-01539-7). Use `python analysis/stage05_physical_benchmark/run_benchmark.py --caravan-dir ... --streamflow-dir ... --output ...` to reconstruct event features from daily inputs, or `python reproduce.py benchmark` to verify the corrected classification with the archived features.

### 4. Probe frozen states

Run `run_state_probe_all.py run`, `run_aligned_physical_probe.py`, `run_rain_runoff_probe.py`, and `run_unseen_mechanism_probe.py` in that order. Each takes `--caravan-dir`, and the default output directories feed the next stage. This branch uses the saved regional holdout and local checkpoints, the shared [event catalog](data/flood_events.csv), and the fixed 370-basin list. The frozen regional encoder excludes target-basin streamflow. The readouts use target-basin ERA5-Land physical labels during fitting and are evaluated on the opposite period.

## Rights

The repository software is released under the [MIT License](LICENSE). The dataset inputs retain the terms of their upstream providers. Raw CAMELS and Caravan archives, trained weights and third-party code archives are obtained or generated separately. See [data provenance](data/README.md) for source links and scope.
