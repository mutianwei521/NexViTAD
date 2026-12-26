#!/bin/bash
# The public-library comparison of the fused features on the production crops: frozen DINOv2, frozen Hiera-H + DINOv2 and
# the two NexViTAD checkpoints against 200 MVTec-AD normal images (one encoder pass for all four feature sources).
# Run after run_x1.sh; then paper/run_final.sh builds the numbers and figures.
cd "$(dirname "$0")" || exit 1
export XFORMERS_DISABLED=1 LOKY_MAX_CPU_COUNT=16 PYTHONIOENCODING=utf-8
PY="${PYTHON:-/d/ProgramData/Anaconda3/envs/dino/python.exe}"
SD="outputs_traverse2_single_decoder/mvtec_combinations/combination_4_size_11"   # single decoder, bottle held out
MP="outputs_traverse1/training_20250608_004010"                  # multi-task decoders + pseudo-labels, bottle held out
"$PY" fpc_fused.py --sources dino_s,frozenHD --ckpts single=$SD,mtlpseudo=$MP --classes 0,1,2,3,4 --libs public200 \
    --seeds 1 --max_crops 400 --tag _x1 > fpc/x1_de.log 2>&1; echo "DE $?"
bash paper/run_final.sh
