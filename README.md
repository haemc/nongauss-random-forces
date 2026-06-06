
Random force extraction and GLE simulation for protein folding dynamics, applied to the Villin headpiece.

## Contents

- `extraction.ipynb` — Extracts the memory kernel Γ(t) and random forces from an MD trajectory via Volterra integral equations (GLE and Mori variants). Outputs kernel, PMF, and random force files used by the simulation notebook.
- `simulate.ipynb` — Runs GLE simulations using the extracted kernel and random forces via a Velocity Verlet integrator with memory friction. Generates the figures presented in the paper.
- `gle_utils.py` — Utility functions for correlation functions and Volterra kernel computation.

## Data

The notebooks expect a directory `villin/` containing trajectory-derived input files (`t.txt`, `x.txt`, `v.txt`, `a.txt`, `m.txt`, `pos.txt`, `kernel.txt`, `rafo.txt`, and fitted objects as `.pkl` files). Access may be requested from the corresponding author.

## Requirements

Python 3 with numpy, scipy, pandas, matplotlib.

## Notes

Notebooks are provided with printed outputs. They cannot be re-executed without the original data files.