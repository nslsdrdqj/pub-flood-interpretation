# Flood interpretation in ungauged basins

Code and source tables for *Assessing the flood interpretability of regional LSTMs in ungauged basins*. We evaluated regional LSTMs in 531 CAMELS basins and analyzed 46,440 observed flood peaks in 370 of them.

The paper cites the [Zenodo archive](https://doi.org/10.5281/zenodo.24678531) of [commit `06d8c23`](https://github.com/nslsdrdqj/pub-flood-interpretation/tree/06d8c239633c6cdf0f51f190c9259fe0d0cc5bcd). The current branch adds figure scripts, supplementary tables and checks for the same event catalog.

## Reproduce the figures and tables

Run these commands from the repository root with Python 3.10.

    python -m pip install -r requirements-analysis.txt
    python reproduce.py all

Results go to `outputs/`. For one analysis, replace `all` with a target below.

| Paper | Target | Output |
| --- | --- | --- |
| Fig. 1 | `types` | Flows from DTW clusters to final flood types |
| Fig. 2 | `nse` | Test NSE map and cumulative distribution |
| Fig. 3 | `context` | Median physical and attribution profiles, with the precipitation interquartile range |
| Fig. 4 | `spatial` | Flood type proportions and basin attributes |
| Figs. 5–6 | `trends` | Frequency and magnitude trends using the 20-event threshold, plus threshold comparisons |
| Fig. 7 | `probes` | Frozen-state readout skill and paired gains over random encoders |
| Fig. S2 and Table S1 | `dtw` | Cluster centers, overlap percentages and archived silhouette scores |
| Table S2 | `benchmark` | Event classifications and agreement before and after refinement |

The [full workflow](docs/reproduction.md) covers training, attribution, DTW refitting, flood classification and the individual event traces in Fig. 3. The [data guide](data/README.md) lists inputs, units and source terms.

## Repository

- [workflow](workflow) contains the model, attribution and readout code.
- [analysis](analysis) contains eight analysis stages.
- [data](data) holds the event catalog, basin lists and source tables.
- [tests](tests) includes checks for the model and the published analyses. Run `python -m unittest tests.test_reproduction` with the analysis dependencies.

The software is released under the [MIT license](LICENSE).
