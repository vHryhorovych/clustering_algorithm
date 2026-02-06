# Sampling Clustering Algorithm

A density-based clustering approach that uses sampling to approximate cluster structure. The implementation is built around the DC-dist (density-connecting distance) and supports experiments and validation of cluster quality.

---

## Overview

This project implements a **sampling clustering algorithm** that explores how sampling strategies affect clustering results. The core logic lives in `sampling_algorithm.py`; supporting code provides distance computation, data generation, experiments, and validation.

---

## Project Structure

| Path                    | Description                                                               |
| ----------------------- | ------------------------------------------------------------------------- |
| `sampling_algorithm.py` | Main algorithm implementation                                             |
| `dc_dist.py`            | DC-distance (density-connecting distance) computation                     |
| `validation.py`         | Validation utilities for cluster quality                                  |
| `experiments/`          | Jupyter notebooks and utilities for running experiments                   |
| `validation/`           | Notebooks for assessing the quality of clusters produced by the algorithm |
| `plots/`                | Saved figures and experiment results                                      |
| `data/`                 | Data generation scripts and datasets                                      |

---

## Experiments

The `experiments/` folder contains notebooks that test the algorithm under different scenarios (e.g., varying sample size, number of points, and other parameters). Precomputed results and figures are stored in the `plots/` folder.

---

## Validation

The `validation/` folder holds two notebooks used to **assess the quality** of the clusters produced by the algorithm (e.g., via internal or external metrics and visual checks).

---

## References

- **`dc_dist.py`** — Taken from the DC-dist paper:  
  _Connecting the DOTS_ by Anna Beer  
  https://dl.acm.org/doi/10.1145/3580305.3599283

- **`data/astro_data_generator.py`** — Taken from the bachelor thesis  
  _Uncertainty in Density-Based Clustering for Astrophysics Data_ by Oleksandr Lymarenko
