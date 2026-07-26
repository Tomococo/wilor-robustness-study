# WiLoR Robustness Study

This repository contains the code, experimental configuration, metadata, and evaluation results for a Visual Media course project investigating the robustness of WiLoR under low-light and motion-blur conditions.

## Overview

The project evaluates the failure behaviour of WiLoR under controlled image corruptions. The benchmark includes multiple low-light levels and motion-blur conditions.

Three image-enhancement strategies were evaluated:

1. Gamma correction
2. Gamma correction followed by CLAHE
3. Selective Gamma-CLAHE enhancement based on image brightness

The selective method enhances severely underexposed images while leaving sufficiently visible images unchanged. This reduces unnecessary modifications to already usable inputs.

## Repository Structure

- `config/`: benchmark configuration
- `scripts/`: corruption generation, enhancement, inference, and summarisation
- `metadata/`: source records, data splits, variants, and low-light statistics
- `results/`: pilot and final-test CSV results
- `figures/`: benchmark preview and condition-check images

## Data

The benchmark was constructed from a controlled subset of hand images. The original and generated image files are not redistributed in this repository. Metadata and generation scripts are provided for reproducibility.

Users must obtain the source images separately and comply with the license and attribution requirements of the original dataset.

## External Dependencies

This project uses the [official WiLoR implementation](https://github.com/rolpotamias/WiLoR).

WiLoR model weights and MANO assets are not included. They must be downloaded from their official sources and used according to their respective licenses.

## Environment

The experiments were conducted with Python 3.10 and a CUDA-enabled PyTorch environment. Additional Python dependencies are listed in `scripts/requirements.txt`.

## Main Scripts

- `scripts/generate_corruptions.py`
- `scripts/lowlight_enhance.py`
- `scripts/run_wilor_conditions.sh`
- `scripts/run_pilot_improvement.sh`
- `scripts/run_test_improvement.sh`
- `scripts/summarize_outputs.py`

## Results

The `results/improved/` directory contains detection summaries and enhancement logs for:

- Gamma correction
- Gamma correction with CLAHE
- Selective Gamma-CLAHE on the pilot set
- Selective Gamma-CLAHE on the final test set

## Acknowledgements

This coursework project builds upon the official WiLoR method and does not claim ownership of the WiLoR model, pretrained weights, MANO assets, or source image dataset.
