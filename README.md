# I2Diff

Official implementation of I2Diff for protein pocket-conditioned 3D molecular
generation, ligand pretraining, fragment optimization, and evaluation.

<p align="center">
  <img src="images/architecture.png" alt="I2Diff architecture" width="100%">
</p>

## Installation

The code was developed with Python 3.11, PyTorch 2.4.0, and CUDA 12.1.

The tested GPU environment can be created with:

```bash
conda env create -f environment.yml
conda activate i2diff
```

For a manual installation, run:

```bash
conda create -n i2diff python=3.11 pip -y
conda activate i2diff
conda install -y -c conda-forge openbabel=3.1.1
python -m pip install -r requirements.txt
python -m pip install torch-scatter==2.1.2 \
  -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
```

Use the matching CPU wheel instead when CUDA is unavailable:

```bash
python -m pip install torch-scatter==2.1.2 \
  -f https://data.pyg.org/whl/torch-2.4.0+cpu.html
```

## Project Structure

```text
configs/                 Training configurations
datasets/                CrossDocked and Molecule3D preprocessing
evaluation/              Geometry, strain, and molecular-property metrics
models/                  I2Diff and diffusion models
environment.yml          Reproducible CUDA environment
train.py                 Training entry point
sample.py                Pocket-conditioned molecular generation
inpaint.py               Fragment optimization entry point
evaluate.py              Table 1 evaluation
```

Run all commands below from the repository root.

## Data Preparation

### CrossDocked2020

Download `crossdocked_pocket10` and `split_by_name.pt` from the
[CrossDocked data folder](https://drive.google.com/drive/folders/1CzwxmTpjbrt83z_wBzcQncq84OVDPurM)
and arrange them as follows:

```text
data/
├── crossdocked_pocket10/
├── split_by_name.pt
└── val_split.pt
```

Process the dataset:

```bash
python datasets/process_crossdock.py data --no_H --dist_cutoff 8.0
```

The processed dataset is written to
`data/processed_crossdock_noH_full_temp`.

### Molecule3D

Prepare the 3M ligand-only pretraining dataset:

```bash
python datasets/process_molecule3d.py
```

Resume an interrupted conversion with:

```bash
python datasets/process_molecule3d.py --resume
```

The memmap dataset is written to `data/molecule3d_pretrain_3m`.

## Checkpoints

Use the following checkpoint layout:

```text
checkpoints/
├── pre_train.ckpt          # 600k-step Molecule3D pretrained model
└── i2diff-best-r1.ckpt     # final I2Diff model
```

The local pretrained file `pre-step-00600000.ckpt` can be renamed without
changing its contents:

```bash
cp checkpoints/pre-step-00600000.ckpt checkpoints/pre_train.ckpt
```

## Training

### Ligand pretraining

Pretraining uses `configs/pretrain.yaml` and runs for 600,000 optimizer steps:

```bash
python train.py --config configs/pretrain.yaml
```

Resume from a checkpoint:

```bash
python train.py --config configs/pretrain.yaml \
  --resume path/to/checkpoint.ckpt
```

### I2Diff fine-tuning

Place the pretrained model at `checkpoints/pre_train.ckpt`, then run:

```bash
python train.py --config configs/train.yaml
```

This stage uses `configs/train.yaml` and initializes model weights without
restoring the pretraining optimizer or training step.

## Molecular Generation

Generate 100 molecules for every CrossDocked test pocket:

```bash
python sample.py checkpoints/i2diff-best-r1.ckpt \
  --test_dir data/processed_crossdock_noH_full_temp/test \
  --outdir outputs/I2Diff \
  --dataset crossdocked \
  --n_samples 100 \
  --batch_size 16 \
  --seed 42
```

Sanitized molecules are written to `outputs/I2Diff/processed`; constrained UFF
relaxation results are written to `outputs/I2Diff/optimized`. Use
`--test_list path/to/pockets.txt` to generate only selected pockets.

## Evaluation

### Strain energy and Table 1

First compute per-molecule strain energies:

```bash
python -m evaluation.strain_energy \
  --model-dir outputs/I2Diff/optimized \
  --model-name I2Diff \
  --output outputs/I2Diff/strain_energy.csv \
  --workers 8
```

Then evaluate clashes, strain, and internal geometry:

```bash
python evaluate.py \
  --model-dir outputs/I2Diff/optimized \
  --model-name I2Diff \
  --receptor-dir data/processed_crossdock_noH_full_temp/test \
  --strain-csv outputs/I2Diff/strain_energy.csv \
  --output-dir outputs/I2Diff/evaluation
```

Each generated SDF must have an exact-name receptor PDB in `--receptor-dir`.
The result is saved as `table1_metrics.csv` in the output directory.

## License

This project is released under the [MIT License](LICENSE).
