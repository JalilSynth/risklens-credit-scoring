#!/usr/bin/env bash
# Whole assistant evaluation, resumable (each step skips finished cases).
# With MANAGE_SERVERS=1 it starts and stops the local llama.cpp servers so that
# the 4B assistant and the 12B judge are never in memory together (16 GB box).
set -euo pipefail
export PYTHONPATH=${PYTHONPATH:-src}
N_PERTURB=${N_PERTURB:-20}
MANAGE=${MANAGE_SERVERS:-0}
serve() { [[ $MANAGE == 1 ]] || return 0; scripts/serve_llms.sh stop; sleep 2; scripts/serve_llms.sh serve "$@"; }

serve assistant embed
python3 -m risklens.evals.run generate --variant rag
python3 -m risklens.evals.run generate --variant no_rag
serve judge
python3 -m risklens.evals.run judge --variant rag
python3 -m risklens.evals.run perturb --n-perturb "$N_PERTURB"
python3 -m risklens.evals.run judge --variant no_rag
python3 -m risklens.evals.run judge --variant rag --with-context   # judge also sees the retrieved docs
[[ $MANAGE == 1 ]] && scripts/serve_llms.sh stop
python3 -m risklens.evals.human --n 20
python3 -m risklens.evals.report
