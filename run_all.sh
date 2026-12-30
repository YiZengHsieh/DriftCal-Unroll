#!/bin/bash
# Full pipeline. DEV=cuda uses a GPU for training (evaluation is CPU code). CPU time on 2 cores: about 6 h.
set -e; DEV=${DEV:-cpu}; T="python train.py --device $DEV"
F="--iters 400 --lr 5e-4 --it 60"; K="--par 1e-2 1e-3 5e-2"; N="--par 1e-2 3e-3 2.5e-2"
for s in 0 1 2; do $T --mode known --seed $s --out ckpt1500; $T --mode nocal --seed $s --out ckpt1500; done
$T --mode nominal --seed 0 --out ckpt1500; $T --mode leadmm --seed 0 --bs 3 --out ckpt1500
$T --mode head --seed 0 --N 256 --bs 4 --iters 1200
for s in 0 1 2; do $T --mode known --seed $s --init ckpt1500/known_s$s.pt $F $K; $T --mode nocal --seed $s --init ckpt1500/nocal_s$s.pt $F $N; done
$T --mode nominal --seed 0 --init ckpt1500/nominal_s0.pt $F $N
$T --mode leadmm --seed 0 --iters 2500 --init ckpt1500/leadmm_s0.pt --lr 1e-3
W="--geom wide --fam measured --N 256 --bs 2 --iters 400 --lr 1e-3"
$T --mode known --seed 0 $W --init ckpt1500/known_s0.pt --tag known_meas
$T --mode nocal --seed 0 $W --init ckpt1500/nocal_s0.pt --tag nocal_meas
python evalall.py tune tunepnp gate main est boundary misspec noise kodak
python measured.py semi real; python runtime.py
python report.py paper_out          # numbers.tex and all tables
python figs.py                      # figures
