#!/usr/bin/env bash
# Whole assistant evaluation, resumable (each step skips finished cases).
set -euo pipefail
export PYTHONPATH=${PYTHONPATH:-src}
N_PERTURB=${N_PERTURB:-20}
python3 -m risklens.evals.run generate --variant rag
python3 -m risklens.evals.run judge --variant rag
python3 -m risklens.evals.run perturb --n-perturb "$N_PERTURB"
python3 -m risklens.evals.run generate --variant no_rag
python3 -m risklens.evals.run judge --variant no_rag
python3 -m risklens.evals.human --n 20
python3 -m risklens.evals.report
