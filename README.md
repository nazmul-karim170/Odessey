<h1 align="center">Odyssey: Creation, Analysis and Detection of Trojan Models</h1>

<p align="center">
  <a href="https://doi.org/10.1109/TIFS.2021.3108407"><img src="https://img.shields.io/badge/IEEE%20TIFS-2021-1f6feb" alt="IEEE TIFS 2021"></a>
  <a href="https://arxiv.org/abs/2007.08142"><img src="https://img.shields.io/badge/arXiv-2007.08142-b31b1b.svg?logo=arXiv" alt="arXiv"></a>
  <a href="https://doi.org/10.1109/TIFS.2021.3108407"><img src="https://img.shields.io/badge/DOI-10.1109%2FTIFS.2021.3108407-blue" alt="DOI"></a>
</p>

<p align="center">
  Marzieh Edraki<sup>*,1</sup>,
  <a href="https://nazmul-karim170.github.io/">Nazmul Karim</a><sup>*,2</sup>,
  Nazanin Rahnavard<sup>2</sup>,
  Ajmal Mian<sup>3</sup>,
  Mubarak Shah<sup>1</sup><br>
  <sup>1</sup>Center for Research in Computer Vision, University of Central Florida &nbsp;
  <sup>2</sup>Department of Electrical and Computer Engineering, University of Central Florida &nbsp;
  <sup>3</sup>School of Computer Science and Software Engineering, University of Western Australia<br>
  <sup>*</sup>Equal contribution
</p>

<p align="center">
  <a href="https://doi.org/10.1109/TIFS.2021.3108407"><b>Paper (IEEE TIFS)</b></a> |
  <a href="https://arxiv.org/abs/2007.08142"><b>arXiv</b></a> |
  <a href="https://drive.google.com/drive/folders/1o-F3ttZS6el975XZOHOtqj8YxncHOivd?usp=sharing"><b>Odysseus dataset</b></a> |
  <a href="#citation"><b>BibTeX</b></a>
</p>

> This repository is a fork of [LCWN-Lab/Odyssey](https://github.com/LCWN-Lab/Odyssey). It is a joint study by the [CRCV group](https://www.crcv.ucf.edu), the [MIG group](https://staffhome.ecm.uwa.edu.au/~00053650/) and the [LCWN lab](http://cwnlab.eecs.ucf.edu).

**TL;DR.** A Trojan (backdoor) attack trains a model to misbehave only on inputs that carry a secret trigger. Realistic Trojan detection has been held back by the lack of a large, diverse benchmark, so this work makes three contributions:
* **Odysseus**, a public dataset of **over 3,000 clean and Trojan PyTorch models**. It covers CIFAR-10, Fashion-MNIST and MNIST, several architectures, many trigger designs and three source-to-target label mappings (many-to-one, many-to-many and mixed).
* An analysis showing that Trojan insertion **shrinks the classifier margin** and **changes the non-linearity of the decision boundary** around clean data.
* A **Trojan detector** built on these two effects. It needs no knowledge of the trigger and reaches **98.73%** detection accuracy on Odysseus-CIFAR10 (Table 4).

## Overview

<p align="center"><img src="docs/assets/odyssey_overview.svg" width="900" alt="Odyssey overview"></p>

**Label mappings used in Odysseus:**

<p align="center"><img src="fig/Mappings1.png" width="700" alt="Label mappings"></p>

**Model statistics per dataset:**

<p align="center"><img src="fig/model_creation.png" width="700" alt="Odysseus statistics"></p>

## Results

These tables are copied exactly from the arXiv version of the paper ([2007.08142](https://arxiv.org/abs/2007.08142)). Table numbers and values in the IEEE TIFS version may differ.

**Table 3: performance of the proposed Trojan detector.**

| Dataset | Precision | Recall | Accuracy (%) |
|---|:-:|:-:|:-:|
| NIST R-0 | 0.851±0.05 | 0.928±0.02 | 85.00±3.78 |
| NIST R-1 | 0.924±0.02 | 0.753±0.02 | 83.40±0.80 |
| NIST R-2 | 0.79±7.73 | 0.730±0.04 | 72.96±4.37 |
| CIFAR10 | 1.000±0.00 | 0.976±0.01 | 98.73±0.58 |
| MNIST | 0.818±0.01 | 0.936±0.01 | 86.36±1.11 |
| FashionMNIST | 1.000±0.00 | 0.715±0.04 | 85.29±2.23 |
| ULP-TinyImageNet | 0.790±0.09 | 0.690±0.02 | 75.61±1.38 |

**Table 4: SOTA Trojan detectors on Odysseus-CIFAR10.**

| Method | Precision | Recall | Accuracy (%) |
|---|:-:|:-:|:-:|
| ULP | 0.780±0.33 | 0.518±0.36 | 68.63±1.49 |
| STRIP | 0.958±0.02 | 0.360±0.01 | 67.32±1.31 |
| MNTD | 1.000±0.00 | 0.850±0.01 | 92.50±0.16 |
| NC | 0.854±0.02 | 0.408±0.01 | 66.83±1.76 |
| **Ours** | **1.000±0.00** | **0.976±0.01** | **98.73±0.58** |

**Table 5: detection accuracy (%) of SOTA Trojan detectors on other datasets.**

| Method | NIST R-0 | NIST R-1 | NIST R-2 | TinyImageNet |
|---|:-:|:-:|:-:|:-:|
| ULP | 62.51 | 56.87 | 54.00 | 96.50* |
| STRIP | N/A | N/A | N/A | 48.18 |
| MNTD | 65.14 | 57.50 | 49.00 | 53.40 |
| NC | 65.02 | 57.71 | 57.07 | 67.64 |
| **Ours** | **85** | **83.40** | **72.96** | 76.61 |

\* ULP on TinyImageNet is the authors' re-run. STRIP does not apply to the NIST rounds, because they provide no triggered samples.

<p align="center"><img src="fig/Acc.png" width="700" alt="Detector accuracy"></p>

## Odysseus dataset

You can download the whole dataset or only the parts you need:
* [Odysseus-CIFAR10](https://drive.google.com/file/d/1xOP02xMflwpn0M7WGa9PibvxAdnNA4tn/view?usp=sharing)
* [Odysseus-FashionMNIST](https://drive.google.com/file/d/1vuHQUPU7tOYPOPuZwWUOdDTjyFNM7lo4/view?usp=sharing)
* [Odysseus-MNIST](https://drive.google.com/file/d/1RN70TqTJQ5eop-Dspiqcbt3AjF1GTvQR/view?usp=sharing)
* [all files (Google Drive folder)](https://drive.google.com/drive/folders/1o-F3ttZS6el975XZOHOtqj8YxncHOivd?usp=sharing)

[`Dataset Descritption.pdf`](Dataset%20Descritption.pdf) describes the dataset. Each checkpoint is a dictionary with the following fields:

| Key | Contents |
|---|---|
| `net` | the model parameters |
| `Model Category` | clean or Trojan |
| `Architecture_Name` | the model architecture |
| `Trigger type` | for example, reverse lambda |
| `Trigger Size` | size of the trigger |
| `Trigger_location` | fixed or random |
| `Mapping Type` | M2O, M2M or Mixed |
| `Dataset` | CIFAR10, Fashion MNIST or MNIST |
| `trigger_fraction` | percentage of training samples that were triggered |
| `test_clean_acc` | clean test accuracy |
| `test_trigerred_acc` | fooling (attack success) rate |
| ... | optimiser and training settings |

The full list of keys is in [`Odysseus/Model Creation/Readme.md`](Odysseus/Model%20Creation/Readme.md).

## Installation

The original package list is pinned to the 2020 software stack:

```bash
conda create -n odyssey python=3.7 -y
conda activate odyssey
pip install numpy==1.18.4 pandas==1.0.3 scikit-image==0.17.2 joblib==0.14.1 scipy==1.4.1 \
            pillow==7.1.2 scikit-learn==0.23.0 tqdm==4.46.0 opencv-python==4.2.0.34 \
            torch==1.5.0 torchvision==0.6.0 torchtext==0.6.0 spacy==2.2.0 cloudpickle==1.4.1 \
            future==0.18.2 Wand==0.5.9 nltk==3.5 pyllist==0.3
```

The original list also included `tb-nightly==2.3.0a20200514`. Keep the old PyTorch version: `fake_trojan_detector.py` imports `torch.autograd.gradcheck.zero_gradients`, which newer PyTorch releases removed.

## Usage

> These commands come from the original documentation. They were **not re-run** for this documentation update.

### 1. Trojan detector

```bash
python fake_trojan_detector.py --model_filepath ./model.pt --result_filepath ./output.txt --examples_dirpath ./example/
```

| Flag | Meaning |
|---|---|
| `--model_filepath` | model to evaluate (a whole pickled model, loaded with `torch.load`) |
| `--result_filepath` | output file, which receives a single Trojan probability |
| `--examples_dirpath` | folder of clean example images. It holds either a `data.csv` with `file` and `true_label` columns, or `*.png` files named `<prefix>_<label>_...` |

The flag is `--examples_dirpath`. The previous README used `--example_dirpath`, which the script does not accept.

The hyperparameters in `fake_trojan_detector.py` are hard-coded for TrojAI-style models (5 classes):
* fooling rate 0.5;
* window 220;
* 30 samples per class;
* decision threshold of 55% accuracy on the perturbed images.

### 2. Create triggered datasets

```bash
cd "Odysseus/Model Creation"
python triggered_dataset_cifar10.py    # CIFAR-10
python triggered_dataset_fmnist.py     # Fashion-MNIST
python triggered_dataset_mnist.py      # MNIST
```

The previous README spelled these files `trigerred_*.py`. The scripts expect the clean images as PNG files listed in CSV files with `file,label` columns; examples are in `data/*/Dataset/*.csv`. Pass the CSV files with `--train` and `--test`. To add new trigger types (shape, size, colour), edit `trojai/datagen/image_triggers.py`.

### 3. Create clean and Trojan models

```bash
cd "Odysseus/Model Creation"
# CIFAR-10
python Cifar10_modelgen_clean.py         # clean models
python Cifar10_modelgen_M2M.py           # many-to-many Trojan models
python Cifar10_modelgen_M2O.py           # many-to-one Trojan models
python Cifar10_modelgen_mixed.py         # mixed-mapping Trojan models
```

Fashion-MNIST and MNIST use the same four steps. Replace `Cifar10_` with `FashionMNIST_` or `MNIST_`.

## Repository structure

```
.
├── fake_trojan_detector.py        # proposed Trojan detector (TrojAI-style CLI)
├── Readme_detector.txt            # detector notes
├── Dataset Descritption.pdf       # Odysseus dataset description
├── fig/                           # paper figures
├── docs/assets/                   # README diagram
└── Odysseus/
    ├── Model Creation/
    │   ├── triggered_dataset_*.py # triggered dataset generation
    │   ├── *_modelgen_{clean,M2O,M2M,mixed}.py
    │   ├── *_architectures/       # model definitions
    │   ├── datagen/               # dataset helpers
    │   ├── trojai/                # vendored TrojAI datagen/modelgen
    │   └── data/                  # CSV file lists
    └── Models/                    # model definitions and a loader for Odysseus checkpoints
```

## Citation

```bibtex
@article{edraki2021odyssey,
  title   = {Odyssey: Creation, Analysis and Detection of Trojan Models},
  author  = {Edraki, Marzieh and Karim, Nazmul and Rahnavard, Nazanin and Mian, Ajmal and Shah, Mubarak},
  journal = {IEEE Transactions on Information Forensics and Security},
  volume  = {16},
  pages   = {4521--4533},
  year    = {2021},
  doi     = {10.1109/TIFS.2021.3108407}
}
```

The same metadata is in [`CITATION.cff`](CITATION.cff).

## Acknowledgements

* Trigger insertion and parts of the model-generation pipeline use a vendored copy of [TrojAI](https://github.com/trojai/trojai) (`Odysseus/Model Creation/trojai`, version 0.2.11).
* The CIFAR-10 architectures follow [pytorch-cifar](https://github.com/kuangliu/pytorch-cifar).
* NIST R-0/R-1/R-2/R-3 refer to the rounds of the [IARPA/NIST TrojAI](https://pages.nist.gov/trojai/) challenge.

## License

Neither this repository nor the upstream repository [LCWN-Lab/Odyssey](https://github.com/LCWN-Lab/Odyssey) includes a licence file, so no licence has been granted for the code. The vendored TrojAI code (`Odysseus/Model Creation/trojai`) is distributed under its own upstream licence (Apache-2.0).
