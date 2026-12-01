# Circular-Gaussian & Skew-t Hidden Markov Model (CGStHMM) for Drosophila Olfactory Navigation in VR

This repository contains the thesis document, behavioral data, analysis scripts, notebooks, and figures for **Smith Gupta (18218268)** on modeling *Drosophila* olfactory navigation in a circular virtual reality (VR) arena using a Circular-Gaussian & Skew-t Hidden Markov Model (CGStHMM).

## Repository Structure

```text
.
├── docs/
│   └── thesis_smith_gupta_18218268.pdf       # Full thesis PDF
├── notebooks/
│   ├── cgsthmm_on_circular_arena.ipynb       # CGStHMM model definition, training & null-model shuffling
│   ├── figures.ipynb                         # Thesis figure generation & statistical tests
│   └── hmm_exploratory.ipynb                 # Exploratory HMM notebook (from analysis/hmm/hmm.ipynb)
├── src/
│   ├── acquisition/                          # FicTrac & VR arena acquisition / control scripts
│   ├── analysis/                             # Trajectory, preference index & kinematics scripts
│   └── hmm/                                  # Standalone CGStHMM Python modules & training scripts
├── config/
│   ├── configFile.txt                        # FicTrac configuration
│   └── configStream.txt                      # FicTrac streaming configuration
├── data/
│   ├── behavioral_data/                      # Per-fly trial CSVs & Data_recordings.xlsx metadata
│   └── derived/                              # Summary CSVs (radial displacement, preference index)
├── figures/                                  # Generated publication & thesis figures (PNG/PDF/SVG)
└── models/                                   # Target directory for trained .pkl models (gitignored)
```

## Setup

1. Clone this repository and create a Python virtual environment (Python 3.10+ recommended):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. **Trained HMM Models (`.pkl`)**:
   Due to GitHub's 100 MB file size limit, pre-trained model files (`trained_hmm_model.pkl` ~121 MB and `trained_null_hmm_model.pkl` ~53 MB) are excluded from Git via `.gitignore`.
   - To regenerate them, run [`notebooks/cgsthmm_on_circular_arena.ipynb`](notebooks/cgsthmm_on_circular_arena.ipynb), which trains both the normal and shuffled-null CGStHMM models and saves them into `models/`.
   - Alternatively, place your existing `.pkl` files inside `models/` before running [`notebooks/figures.ipynb`](notebooks/figures.ipynb).

3. **Raw Experimental Videos**:
   Raw FicTrac `.avi` videos and `.dat` logs are excluded from this repository to keep the repository lightweight. Processed per-trial behavioral CSVs are included in `data/behavioral_data/`.

## Running the Notebooks

Launch Jupyter from the repository root or `notebooks/` directory:

```bash
jupyter lab notebooks/
```

Both `cgsthmm_on_circular_arena.ipynb` and `figures.ipynb` use relative paths (`data/behavioral_data/`, `models/`, `figures/`) and do not require Google Drive mounting when run locally.
