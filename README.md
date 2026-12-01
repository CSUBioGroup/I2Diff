# I2Diff

<p align="center">
  <img src="images/architecture.png" alt="I2Diff architecture" width="100%">
</p>

## Installation

This project was developed with Python 3.11, PyTorch 2.4.0, and CUDA 12.1. Create and activate the environment with:

```bash
conda env create -f environment.yml
conda activate i2diff
```

## Project Structure

```text
configs/                 Training configurations
datasets/                CrossDocked, Molecule3D, and POKMOL data
evaluation/              Geometry, strain-energy, and molecular-property evaluation
models/                  I2Diff and diffusion models
environment.yml          CUDA environment configuration
train.py                 Training entry point
sample.py                Molecular generation entry point
inpaint.py               Fragment optimization entry point
evaluate.py              Evaluation entry point
```

Run all commands below from the repository root.

## Data Preparation

The data, model checkpoints, and generated results used in this project are available from [Google Drive](https://drive.google.com/drive/folders/1ccc6N71gJEanDtkFyWgT6kjYyoZnMWy5).

### CrossDocked2020

Download `crossdocked_pocket10`, `split_by_name.pt`, and `val_split.pt`, then arrange them as follows:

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

The processed dataset is saved to `data/processed_crossdock_noH_full_temp`.

### Molecule3D

Prepare the pretraining dataset containing three million ligands:

```bash
python datasets/process_molecule3d.py
```

The processed memmap dataset is saved to `data/molecule3d_pretrain_3m`.

### POKMOL

Place the 32 POKMOL-3D target directories in `data/pokmol_raw/Targets`, then run:

```bash
python datasets/process_pokmol.py
```

The processed data is saved to `data/pokmol_input_noH`.

## Checkpoints

Arrange the model checkpoints as follows:

```text
checkpoints/
├── pre_train.ckpt          # Molecule3D model pretrained for 600k steps
└── i2diff-best-r1.ckpt     # Final I2Diff model
```

## Training

### Ligand Pretraining

Pretraining uses `configs/pretrain.yaml` and runs for 600,000 optimizer steps:

```bash
python train.py --config configs/pretrain.yaml
```

### I2Diff Fine-Tuning

Place the pretrained model at `checkpoints/pre_train.ckpt`, then run:

```bash
python train.py --config configs/train.yaml
```

This stage uses `configs/train.yaml` and loads only the pretrained model weights without restoring the pretraining optimizer state or training step.

## Molecular Generation

### CrossDocked2020

Generate molecules for each protein pocket in the CrossDocked test set:

```bash
python sample.py checkpoints/i2diff-best-r1.ckpt \
  --test_dir data/processed_crossdock_noH_full_temp/test \
  --outdir outputs/I2Diff \
  --dataset crossdocked \
  --n_samples 100 \
  --batch_size 16
```

### POKMOL

Generate molecules for each POKMOL target:

```bash
python sample.py checkpoints/i2diff-best-r1.ckpt \
  --test_dir data/pokmol_input_noH \
  --outdir outputs/I2Diff_POKMOL \
  --dataset pokmol \
  --n_samples 100 \
  --batch_size 16
```

## Fragment Optimization

Specify fixed atoms in a reference ligand and generate optimized molecules:

```bash
python inpaint.py checkpoints/i2diff-best-r1.ckpt \
  --pdbfile path/to/complex.pdb \
  --ref_ligand A:101 \
  --fix_atoms C1 C2 N1 \
  --outfile outputs/inpaint.sdf
```

The `--ref_ligand` argument uses the `chain ID:residue number` format, and `--fix_atoms` accepts atom names from the reference ligand.

## Evaluation

First, compute the strain energy of each molecule:

```bash
python -m evaluation.strain_energy \
  --model-dir outputs/I2Diff/optimized \
  --model-name I2Diff \
  --output outputs/I2Diff/strain_energy.csv
```

Then evaluate steric clashes, strain energy, and intramolecular geometry:

```bash
python evaluate.py \
  --model-dir outputs/I2Diff/optimized \
  --model-name I2Diff \
  --receptor-dir data/processed_crossdock_noH_full_temp/test \
  --strain-csv outputs/I2Diff/strain_energy.csv \
  --output-dir outputs/I2Diff/evaluation
```

Each generated SDF file must have a receptor PDB file with the same name in `--receptor-dir`. The evaluation results are saved as `table1_metrics.csv` in the output directory.

For questions, please contact chenyan040406@163.com.
