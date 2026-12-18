# KTGACCI

## Requirements

- Python 3.8.18
- PyTorch 1.13.1+cu116 (CUDA 11.6)
- PyTorch Geometric 2.3.1
- torch-scatter 2.1.1+pt113cu116
- torch-sparse 0.6.17+pt113cu116
- NumPy 1.22.4
- pandas 2.0.3
- scikit-learn 1.3.2
- SciPy 1.10.1
- rich 14.1.0
- SymPy 1.13.3
- PyYAML 6.0.3

## Installation

Create and activate the Conda environment from the repository root.

```bash
conda env create -f environment.yml
conda activate ktgacci
```

For a Git clone, use `git lfs pull` to download the Breast dataset.

## Running the Model

Run KTGACCI on the Breast dataset.

```bash
python main.py --inputdirpath data/breast/breast_dataframe.csv --studyname breast --no_lr --use_pca --pca_n_components 300 -o out/breast
```

The default early-stopping patience is 50 epochs.
