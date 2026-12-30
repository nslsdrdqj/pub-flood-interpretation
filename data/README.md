# Data provenance and dictionary

This package contains processed analysis results for the published workflow. Original time series are distributed by the upstream providers.

| Source | Role | Access |
| --- | --- | --- |
| CAMELS-US hydrometeorological series and static attributes | Streamflow model data, observed flood peaks and basin attributes | [NCAR download and terms](https://ral.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-large-sample-studies-dataset-downloads), [time series DOI](https://doi.org/10.5065/D6MW2F4D), [attribute DOI](https://doi.org/10.5065/D6G73C3Q) |
| Caravan ERA5-Land-derived daily series | Physical context, refinement, benchmark and probing targets | [Caravan dataset](https://zenodo.org/records/7540792), [Caravan article](https://doi.org/10.1038/s41597-023-01975-w) |
| U.S. Census Bureau cartographic boundaries, 2010, 1:500,000 | State outlines for maps | [Census Bureau source and documentation](https://www2.census.gov/geo/tiger/GENZ2010/) |
| Zhang et al. event classification | Published benchmark thresholds and reference procedure | [Article](https://doi.org/10.1038/s41558-022-01539-7), [upstream code](https://zenodo.org/records/7319421) |

## Event catalog

`flood_events.csv` is the shared catalog for trends and state probing. It contains 46,440 observed peak events in 370 basins. Keep basin IDs as strings to preserve leading zeroes.

| Field | Definition |
| --- | --- |
| event_id | Unique key formed as scenario, eight-digit basin ID and peak date separated by vertical bars |
| scenario | Direction of the reciprocal training and test split |
| basin_id | Public CAMELS-US gauge ID |
| peak_date | Date of the observed daily streamflow peak, ISO 8601 |
| water_year | Water year named by its ending calendar year, October through September |
| observed_peak_mm_day | Area-normalized observed peak streamflow, mm/day |
| cohort | Held-out fold used for the event's regional prediction |
| array_index | Zero-based row index in the attribution arrays |
| cluster | Identifier of the initial four-cluster DTW fit |
| original_class | Category after the two recent precipitation clusters were merged, before physical refinement |
| new_class | Final class: 1 snowmelt-dominated floods, 2 recent precipitation-dominated floods, 3 excess soil moisture-dominated floods |
| original_class_name, new_class_name | Labels preserved from the source assignment table |
| swe_screen_category, remaining_mechanism_category | Physical screening labels, when applicable |
| reassignment_reason | Rule applied by the physical refinement workflow or original assignment retained |

## Figure source tables

| Paper | Data under `data/` | Interpretation |
| --- | --- | --- |
| Fig. 1 | `flood_events.csv` | Cross-tabulate `cluster` against `new_class`. Percentages use all 46,440 events. |
| Fig. 2 | `source_data/nse` | The plot includes the 514 of 531 basins with mean test NSE at least −1. |
| Fig. 3 | `source_data/physical_context` | Of 46,440 events, 45,183 have at least 54 valid observations in the last 60 calendar days. The 60-day file includes physical quantiles and the last 60 input lags of attribution. The 720-day file holds SWE and antecedent soil moisture quantiles. In both, `lag_day=1` marks the peak. |
| Fig. 4 | `source_data/spatial` | Basin totals, fractions, attributes and 12 Spearman tests with raw p and BH-adjusted q. |
| Figs. 5–6 | `source_data/trends/min_20` | Annual values, HAC tests and adjusted q for water years 1982–2010. The scripts regenerate trailing 360-day series. |
| Fig. 7 | `source_data/state_probes` | `value` is G, the fractional MSE reduction relative to the meteorological and seasonal baseline. `fraction_positive` in the summary measures G > 0 within a method. The paired statistic uses trained G minus random G. |
| Fig. S2, Table S1 | `source_data/dtw` | Centers for both fits, counts with k=3 in rows and k=4 in columns, and the eight mean silhouette scores before refinement. |
| Table S2 | `source_data/benchmark` | Event features, reference labels and agreement. The comparison excludes 10,465 rain-on-snow and 538 data-limited events. The two English tables use the same 35,437 events, with reference types in rows and the study types in columns. |

Runtime inputs in the analysis directories contain the corresponding module-specific fields. Original third-party data and code remain subject to their upstream terms.

## Training input schema

The 27 static columns follow Q in this order:

    elev_mean, slope_mean, area_gages2, p_mean, pet_mean, aridity, p_seasonality, frac_snow, high_prec_freq, high_prec_dur, low_prec_freq, low_prec_dur, frac_forest, lai_max, lai_diff, gvf_max, gvf_diff, soil_depth_pelletier, soil_depth_statsgo, soil_porosity, soil_conductivity, max_water_content, sand_frac, silt_frac, clay_frac, organic_frac, geol_permeability

The merged CAMELS input is prepared separately from the upstream series and attributes. The published repository documents the schema and starts its training workflow from the merged CSVs.
