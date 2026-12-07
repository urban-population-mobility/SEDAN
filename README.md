# SEDAN

**Fusing Urban Structure and Semantics: A Conditional Diffusion Model for Cross-City OD Matrix Generation**

This repository provides the implementation of **SEDAN**, a conditional diffusion model for cross-city origin–destination (OD) matrix generation.

SEDAN integrates regional semantic attributes and spatial information into a graph-based diffusion framework. It employs a Graph Transformer to model interactions between regions and uses spatial conditions to guide the OD matrix denoising process.

## Overview

SEDAN aims to generate OD matrices for cities with limited or unavailable OD observations by leveraging regional attributes and spatial structures.


## Repository Structure

```text
SEDAN/
├── README.md
└── SEDAN/
    ├── main.py
    ├── data_load.py
    ├── model.py
    ├── train.py
    ├── eval.py
    └── utils/
        ├── MyLogger.py
        ├── metrics.py
        ├── procedure.py
        └── tool.py
```

### Main Components

| File | Description |
|---|---|
| `main.py` | Main entry point for configuration, data loading, model initialization, training, and testing. |
| `data_load.py` | Loads and preprocesses city-level data and constructs graph datasets. |
| `model.py` | Implements the SEDAN architecture, Graph Transformer, denoising network, and diffusion process. |
| `train.py` | Implements model training, validation, and checkpoint selection. |
| `eval.py` | Performs OD generation and evaluation on the test set. |
| `utils/MyLogger.py` | Records training logs, validation results, and model checkpoints. |
| `utils/metrics.py` | Implements evaluation metrics for OD matrices and regional features. |
| `utils/procedure.py` | Provides experiment configuration, random seed, and device utilities. |
| `utils/tool.py` | Provides data normalization, batching, masking, timestep embeddings, and other utility functions. |

## Requirements

The implementation is based on Python and PyTorch, with the following main dependencies:

- PyTorch
- Deep Graph Library (DGL)
- NumPy
- SciPy
- scikit-learn
- tqdm
- Matplotlib


## Data Preparation

The datasets are not included in this repository.

Each city is represented by five NumPy arrays. Place the data under the `data/` directory inside the `SEDAN/` source-code directory.

```text
SEDAN/
├── main.py
├── data/
│   ├── city_1/
│   │   ├── demos.npy
│   │   ├── pois.npy
│   │   ├── dis.npy
│   │   ├── od.npy
│   │   └── adj.npy
│   ├── city_2/
│   │   └── ...
│   └── ...
└── ...
```

The required data files are:

| File | Description |
|---|---|
| `demos.npy` | Regional demographic features |
| `pois.npy` | Regional POI features |
| `dis.npy` | Pairwise geographical distance matrix |
| `od.npy` | Ground-truth OD flow matrix |
| `adj.npy` | Regional adjacency matrix |

For each city, the demographic and POI features should have the same number of regions. The distance, OD, and adjacency matrices should all have shape \(N \times N\), where \(N\) is the number of regions.

All arrays must follow the same regional ordering.

The data loader concatenates demographic and POI features to construct regional node attributes and applies the configured normalization procedures.

