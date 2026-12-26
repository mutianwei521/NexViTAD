#!/bin/bash
# X1: adapted against frozen NexViTAD features on the production crops (paired-window protocol). Run from evaluation;
# run_x1_de.sh adds the public MVTec-AD library for the same feature sources afterwards.
cd "$(dirname "$0")" || exit 1
export XFORMERS_DISABLED=1 LOKY_MAX_CPU_COUNT=16 PYTHONIOENCODING=utf-8
PY="${PYTHON:-python}"
C="0,1,2,3,4"                                                     # the five main classes
SD="outputs_traverse2_single_decoder/mvtec_combinations/combination_4_size_11"   # single decoder, bottle held out
MP="outputs_traverse1/training_20250608_004010"                  # multi-task decoders + pseudo-labels, bottle held out
L="self_ok10,self_ok50"
"$PY" fpc_fused.py --sources dino_s,dino_blur,hiera,frozenHD --classes $C --libs $L --seeds 5 --max_crops 400 --tag _x1 > fpc/x1_a.log 2>&1; echo "A $?"
"$PY" fpc_fused.py --sources "" --ckpts single=$SD --classes $C --libs $L --seeds 5 --max_crops 400 --tag _x1 > fpc/x1_b.log 2>&1; echo "B $?"
"$PY" fpc_fused.py --sources "" --ckpts mtlpseudo=$MP --classes $C --libs $L --seeds 5 --max_crops 400 --tag _x1 > fpc/x1_c.log 2>&1; echo "C $?"
# sensitivity to the choice of checkpoint: all twelve single-decoder checkpoints, 100 crops per class, three draws
S="outputs_traverse2_single_decoder/mvtec_combinations"
for g in "4 3 1 2" "5 6 7 8" "9 10 11 12"; do
  K=""; for n in $g; do K="$K,ck$n=$S/combination_${n}_size_11"; done
  "$PY" fpc_fused.py --sources "" --ckpts "${K:1}" --classes $C --libs self_ok50 --seeds 3 --max_crops 100 --tag _x1s > fpc/x1s_${g// /_}.log 2>&1; echo "S $g $?"
done
echo X1_ALL_DONE
