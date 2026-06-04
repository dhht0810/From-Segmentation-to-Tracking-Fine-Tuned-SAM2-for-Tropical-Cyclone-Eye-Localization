# From Segmentation to Tracking: Fine-Tuned SAM2 for Tropical Cyclone Eye Localization

This repository contains the data and code used for the research manuscript "From Segmentation to Tracking: Fine-Tuned SAM2 for Tropical Cyclone Eye Localization". The code implements data preparation, fine-tuning of a SAM2-based segmentation model for tropical cyclone eye localization, and inference/tracking utilities used in the experiments.

## Repository structure

- `data_process.py` - data preprocessing and augmentation utilities.
- `dataset.py` - dataset loaders and PyTorch Dataset implementations.
- `train.py` - training / fine-tuning entrypoint used to train the SAM2 model variants.
- `infer.py` - inference script to run the trained model for eye localization and produce outputs.
- `loss.py` - loss functions used for training and evaluation.
- `utils.py` - helper utilities for training, evaluation, and visualization.
- `finetune_data/` - prepared training artifacts used for fine-tuning (images, masks, etc.).
- `organized_storms/` - source imagery and per-storm folders used in experiments.
- `dataset/` - CSV indexes and split files (e.g., `sam_10years_train_fms.csv`).

## Data

The `finetune_data/` folder contains image tiles and mask resources used to fine-tune the segmentation model. The `organized_storms/` directory holds raw storm-centric image sequences organized by storm ID used for tracking experiments. Key CSVs in `dataset/` index and split the examples used in the paper.

Important files:

- [data_process.py](data_process.py)
- [dataset.py](dataset.py)
- [finetune_data](finetune_data/)
- [organized_storms](organized_storms/)
- [dataset/](dataset/)

If you need to re-generate the fine-tuning inputs from Merra-2 , use `data_process.py` to create masks and tiles according to the experiment configuration.

## Usage

Training:

```bash
python train.py
```

Inference / tracking:

```bash
python infer.py
```


## Reproducing results

- Use the same CSV splits from `dataset/` and the `finetune_data/` assets to reproduce training runs.
- Save model checkpoints and log training hyperparameters (seed, learning rate, optimizer state) to ensure reproducibility.

