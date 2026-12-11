# stVirtual

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23192164.svg)](https://doi.org/10.5281/zenodo.23192164)

stVirtual is a niche-informed multi-agent generative framework for reconstructing intermediate tissue states in 3D and 4D and inferring population-level transitions from sparse spatial, temporal, and disease-stage measurements. 

![stVirtual](Slogan.png)

Detailed documentation, installation instructions, and step-by-step tutorials are available at stVirtual documentation: https://stVirtual-tutorial.readthedocs.io/en/latest/.

## Installation

stVirtual was tested on a workstation with an Intel Xeon Platinum 8473C CPU (208 logical cores), 512 GB of system RAM, and an NVIDIA RTX PRO 6000 GPU (96 GB of GPU memory), running Ubuntu 24.04.3 LTS and Python 3.12.11. CUDA acceleration is recommended.

Resource requirements vary by dataset size, from 16 GB of system RAM and 8 GB of GPU memory for standard tasks (e.g., human gastric cancer) to 64 GB and 24 GB, respectively, for Mbrain and Membryo. Larger datasets, such as Mcardiac and HMLN, require up to 256 GB of system RAM and 80 GB of GPU memory. See our runtime and resource benchmarks for [details](https://stvirtual-tutorial.readthedocs.io/en/latest/docs/runtime-and-resources.html).

### System requirements

The current release supports Linux (x86_64) with Python 3.12. 

### Install with conda

Install [conda](https://docs.anaconda.com/anaconda/install/index.html), then create the `stvirtual` environment:

```bash
git clone https://github.com/YjZhou16/stVirtual.git
cd stVirtual
conda create -n stvirtual python=3.12.11 -y
conda activate stvirtual
pip install -r requirements.txt
source env/activate.sh
python -c "from stvirtual.models import stage1_3d, stage2_3d; print('stVirtual models ready')"
```

The `requirements.txt` file specifies the required dependencies. If needed, install a CUDA-compatible PyTorch build before installing the remaining dependencies.

### Estimated installation time:

- Existing CUDA-compatible environment: 5-15 minutes
- Fresh Linux environment: 20-60 minutes
- CPU-only Linux environment: 15-45 minutes

## Quick start

Follow the [Quick start](https://stvirtual-tutorial.readthedocs.io/en/latest/docs/quickstart.html) using the Mbrain dataset to explore the basic workflow of stVirtual.

## Data availability

Dataset sources, download links, required input files, and directory structures are provided in the [Data availability](https://stvirtual-tutorial.readthedocs.io/en/latest/docs/data.html) section of the documentation. 

## Tutorials

[Notebook tutorials](https://stVirtual-tutorial.readthedocs.io/en/latest/) cover preprocessing, training, results, and perturbation experiments.

- Quick start — [Mbrain](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mbrain/index.html).
- 3D tissue reconstruction — [HMLN](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/HMLN/index.html), [Mbrain](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mbrain/index.html), and [Human breast cancer](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/human_breast_cancer/index.html).
- Temporal reconstruction of tissue development — [Membryo](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Membryo/index.html), and [Mcardiac_EA](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mcardiac_EA/index.html).
- Reconstruction of cancer progression — [Human gastric cancer](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/human_gastric_cancer/index.html), and [Human lung cancer](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/human_lung_cancer/index.html).
- 4D spatiotemporal reconstruction — [Mcardiac](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mcardiac/index.html).

- In silico Perturbation — [Human gastric cancer](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/human_gastric_cancer/perturb/index.html), [Human lung cancer](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/human_lung_cancer/perturb/index.html), [Mcardiac](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mcardiac/perturb/index.html), and [Mcardiac_EA](https://stvirtual-tutorial.readthedocs.io/en/latest/experiments/Mcardiac_EA/perturb/index.html).

## Citation

Yijin Zhou, ..., Luonan Chen*, Chunman Zuo*. Reconstructing tissue-state transitions and enabling in silico perturbation from spatial omics through niche-informed multi-agent learning. Under review (2026).
