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
python main.py run --demo                 # the bundled mouse example (data, coordinates, atlas)
python main.py run --data my_study.csv    # your data, with the paper's settings
python main.py run --data my_study.csv --coords my_coords.csv --atlas my_atlas.mnc --brain-type human
python main.py run --data my_study.csv --set-config    # review and change the settings first
python main.py run --data my_study.csv --config my_settings.json
python main.py run --help                 # all options
```

**Inputs**

| Option | File | Needed for |
|---|---|---|
| `--data` (required) | CSV, one row per subject: the group in the first column, then one column per region (e.g. SUVR). The header holds the region names. | everything |
| `--coords` | CSV with region, x, y, z (header optional). Its regions must be exactly those of the data file; any mismatch is reported region by region. | 3D brain figures |
| `--atlas` | Atlas image (e.g. MINC) the coordinates refer to | 3D brain figures |

The region names come from the data file's header; there is no separate labels file. The 3D brain figures are drawn
only when both `--coords` and `--atlas` are given; the summary at the start of a run lists what will be produced.

**Settings.** By default the networks are built with the settings of the paper: MS scheme with 9,300 bootstrap
samples per group, mean representative network, FDR (Benjamini-Hochberg) at α = 0.0001 and probability-map threshold
θ = 1 − α. `--set-config` opens an editor of all the method's settings (network construction and graph-measure
statistics), which can save them to a JSON file for `--config`. `python main.py config` prints the defaults, and
every run writes the settings it used to `config.json` in its output folder.

The example data in `input/dummy_mice_data.csv` is simulated: 40 subjects per group drawn from multivariate normal
distributions with two different correlation structures (`python scripts/simulate_example_data.py` regenerates it).

`run` builds the networks, draws them and runs the graph analysis. The graph analysis is the slow part, because
every permutation rebuilds both groups' networks with the full method: `--no-measures` skips it, and
`--set-config` can lower the number of samples or permutations for a quick look.

Other commands:
```bash
python main.py config                   # the method's default settings (or: config my_settings.json)
python main.py measures                 # list the graph measures
python main.py measures modularity      # documentation of one measure
python main.py docs                     # regenerate docs/graph_measures.md after changing a measure
```

**Outputs** (in `results/`, `results/demo/` for `--demo`, or `--output-dir`):

| File | Content |
|---|---|
| `run.log` | Timestamped log of the run (stages, and progress every 10% of each long step): `tail -f results/run.log` |
| `config.json` | The settings of the run (reusable with `--config`) |
| `networks/<group>_network.csv` | Each group's network (region × region weights) |
| `networks/<group>_heatmap.*`, `<group>_circle_plot.*` (png, pdf, svg), `<group>_brain.png` | Network figures |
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
