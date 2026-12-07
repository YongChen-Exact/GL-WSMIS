#!/bin/bash

EXP_PATH="./runs"
ROOT="./data/NCI-ISBI-2013"

python run.py \
    -m gl_wsmis \
    --data prostate \
    --model unet \
    -bs 8 \
    --exp_path "$EXP_PATH" \
    --root "$ROOT" \
    --spatial_size 224 \
    --in_channels 1 \
    --opt sgd \
    --lr 1e-2 \
    --lr_min 1e-4 \
    --lr_scheduler cos \
    --max_ite 15000 \
    --num_levels 2 \
    --data_size_rate 1 \
    --device 0 \
    --seed 0
