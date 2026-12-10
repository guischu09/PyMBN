# PyMBN: Python Multiple-Sampling Brain Networks 🧠

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

PyMBN is a Python implementation of the Multiple Sampling (MS) scheme for constructing stable Metabolic Brain Networks, as proposed in our [research paper](https://doi.org/10.1162/netn.a.23).



## 🚀 Features

- Multiple Sampling scheme implementation for stable network construction
- 32 graph measures (22 global, 10 per region: integration, segregation, modularity, small-worldness, centrality, hubs), each documented
  in [docs/graph_measures.md](docs/graph_measures.md)
- Group comparisons with permutation tests and FDR correction, including density-independent comparisons
- Network figures (heatmaps, circle plots, 3D brains) and publication-ready figures of the graph measures

![Network Visualization](.figs/outputs.png)


## 🔧 Installation

1. **Set up Environment** (requires [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html))
```bash
# Create and activate environment
micromamba create -n pymbn python=3.14 pip -c conda-forge  # any Python >= 3.10 works
micromamba activate pymbn

# Install dependencies
pip install -r requirements.txt
```

2. **Install System Dependencies** (Ubuntu/Debian)
```bash
sudo apt-get install python3-tk libgl1 libegl1 libgomp1 build-essential
```
A C compiler is required: the graph analysis compiles its C kernels (`src/native/kernels.c`) the first time it
runs and caches them in `~/.cache/pymbn`. Inside a conda environment, `micromamba install -c conda-forge c-compiler`
works too.

## 💻 Usage

1. **Activate Environment**
```bash
micromamba activate pymbn
```

2. **Run Analysis**
```bash
python main.py run                      # the example data in input/, default parameters
python main.py run --help               # all options
python main.py run --data my_data.csv --labels my_labels.csv --coords my_coords.csv --atlas my_atlas.mnc \
    --method ms_scheme --n-samples 1000 --n-permutations 5000 --workers -1
```

The data CSV has one row per subject: the group in the first column, then one column per region.

The example data in `input/dummy_mice_data.csv` is simulated: 40 subjects per group drawn from multivariate normal
distributions with two different correlation structures (`python scripts/simulate_example_data.py` regenerates it).

`run` builds the networks, draws them and runs the graph analysis. The graph analysis is the slow part, because
every permutation rebuilds both groups' networks: use `--workers -1` to use all cores, `--no-measures` to skip it,
or fewer `--n-permutations` for a quick look.

Other commands:
```bash
python main.py measures                 # list the graph measures
python main.py measures modularity      # documentation of one measure
python main.py docs                     # regenerate docs/graph_measures.md after changing a measure
```

**Outputs** (in `results/`, or `--output-dir`):

| File | Content |
|---|---|
| `<group>_heatmap.*`, `<group>_circle_plot.*` (png, pdf, svg), `<group>_brain.png` | Network figures |
| `graph_measures/global_measures.csv` | Each global measure per group, with its confidence interval |
| `graph_measures/nodal_measures.csv` | Each nodal measure per group and region, with its confidence interval |
| `graph_measures/density_curves.csv` | Measures across network densities (proportional thresholding) |
| `graph_measures/group_comparisons_global.csv` | Group differences: z, permutation p, FDR q |
| `graph_measures/group_comparisons_nodal.csv` | The same for every region |
| `graph_measures/measure_samples.csv`, `permutation_null.csv` | Sampling and permutation distributions |
| `graph_measures/figures/*.{png,pdf,svg}` | Figures of all the above (choose formats with `--format`) |

How the measures are computed and compared is described in [docs/graph_measures.md](docs/graph_measures.md).

3. **Run Tests** (optional)
```bash
pip install pytest
pytest
```


## 📖 Methods
For detailed methodology, please refer to our paper: [Stable brain PET metabolic networks using a multiple sampling scheme](https://doi.org/10.1162/netn.a.23)

## 📬 Contact
Guilherme Schu - guischu09@gmail.com
