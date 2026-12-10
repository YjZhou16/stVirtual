# stVirtual

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23192164.svg)](https://doi.org/10.5281/zenodo.23192164)

stVirtual, a niche-informed multi-agent generative framework for reconstructing intermediate tissue states in 3D and 4D and inferring population-level transitions from sparse measurements across space, time, and disease stages.

![stVirtual](Slogan.png)

### The implementations of stVirtual, as well as tutorials, can be found at https://stVirtual-tutorial.readthedocs.io/en/latest/.

## Installation

The code was tested on a workstation equipped with a 208-core Intel(R) Xeon(R) Platinum 8473C CPU, 512 GB of RAM, and an NVIDIA RTX PRO 6000 GPU with 96 GB of RAM, running Ubuntu 24.04.3 LTS and Python 3.12.11. If possible, stVirtual should be run with CUDA acceleration. 

Resource requirements range from 16 GB of system RAM and 8 GB of GPU memory for standard tasks (e.g., human gastric cancer) to 64 GB of system RAM and 24 GB of GPU memory for datasets like Mbrain and Membryo. Larger-scale datasets (such as Mcardiac and HMLN) require the most resources, up to 256 GB of system RAM and 80 GB of GPU memory. For more details, please see our [test](https://stvirtual-tutorial.readthedocs.io/en/latest/docs/runtime-and-resources.html).

### System requirements

The model runtime is distributed as a precompiled wheel for CPython 3.12 on Linux x86_64.

### Install with conda

Install [conda](https://docs.anaconda.com/anaconda/install/index.html), then create the stVirtual environment:

```bash
git clone https://github.com/YjZhou16/stVirtual.git
cd stVirtual
conda create -n stvirtual python=3.12.11 -y
conda activate stvirtual
pip install -r requirements.txt
source env/activate.sh
python -c "from stvirtual.models import stage1_3d, stage2_3d; print('stVirtual models ready')"
```

`requirements.txt` first installs the standard dependencies (including the default PyTorch build), then installs the bundled `stvirtual-core` wheel, and finally installs the public package in editable mode (-e .). The wheel checksum is recorded in `wheels/SHA256SUMS`.

### Typical installation time:

- Existing CUDA/PyTorch-compatible environment: 5-15 minutes
- Fresh Linux workstation with package downloads: 20-60 minutes
- CPU desktop: 15-45 minutes

## Start with an example

Follow the [Quick-start](https://stvirtual-tutorial.readthedocs.io/en/latest/docs/quickstart.html) to quickly get started with stVirtual.

## Data availability

Data sources, required files, and local folders are listed in the **Input data** section of each [Data availability](https://stvirtual-tutorial.readthedocs.io/en/latest/docs/data.html) below.

## Tutorials

[Notebook tutorials](https://stVirtual-tutorial.readthedocs.io/en/latest/) cover preprocessing, training, results, and perturbation experiments.

- Quick start — [Mbrain](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mbrain/index.html).
- 3D tissue reconstruction — [HMLN](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/HMLN/index.html), [Mbrain](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mbrain/index.html), and [Human breast cancer](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/human_breast_cancer/index.html).
- Developmental reconstruction across time — [Membryo](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Membryo/index.html), and [Mcardiac_EA](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mcardiac_EA/index.html).
- Cancer progression across stages — [Human gastric cancer](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/human_gastric_cancer/index.html), and [Human lung cancer](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/human_lung_cancer/index.html).
- 4D spatiotemporal development reconstruction — [Mcardiac](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mcardiac/index.html).

- Perturbation — [Human gastric cancer](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/human_gastric_cancer/perturb/index.html), [Human lung cancer](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/human_lung_cancer/perturb/index.html), [Mcardiac](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mcardiac/perturb/index.html), and [Mcardiac_EA](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mcardiac_EA/perturb/index.html).

## Citation

Yijin Zhou, Kai Li, Luonan Chen*, Chunman Zuo*. Reconstructing tissue-state transitions and enabling in silico perturbation from spatial omics through niche-informed multi-agent learning. Under review (2026).
