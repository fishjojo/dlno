#!/usr/bin/env bash
set -e
python -m pip install --upgrade pip
python -m pip cache purge
pip install wheel
pip install pytest
pip install pytest-cov
pip install numpy
pip install scipy
pip install h5py
pip install --only-binary pyscf pyscf
pip install opt_einsum
