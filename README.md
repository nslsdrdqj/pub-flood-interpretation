# Flood interpretation in ungauged basins

Code and source tables for *Evaluating the potential of machine learning for flood interpretation in ungauged basins*. The study evaluates regional LSTMs in 531 CAMELS basins and analyzes 46,440 observed flood peaks in a fixed subset of 370 basins.

## Reproduce the results

From the repository root, with Python 3.9 or 3.10:

    python -m pip install -r requirements-analysis.txt
    python reproduce.py all

The command writes the performance, spatial, trend, and state-probe figures and the physical benchmark tables to the local outputs directory. Use `--statistics-only` to recalculate trends without rendering the trend figures.

For model training, flood classification, and reconstruction of the physical-context figure, see [full reproduction](docs/reproduction.md).

## Repository layout

| Location | Contents |
| --- | --- |
| [workflow](workflow) | Data preparation, model training, attribution and state probing |
| [analysis](analysis) | Eight analysis stages, from peak attribution through state probing |
| [data](data/README.md) | Shared flood event catalog, basin lists and figure source tables |
| [tests](tests) | Checks for data splits, model inputs, attribution and state probing |

The software is licensed under [MIT](LICENSE). Data sources and their terms are listed in the [data documentation](data/README.md).
