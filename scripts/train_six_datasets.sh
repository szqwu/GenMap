#!/bin/bash
# GenMap-14B (LoRA rank 256) on ScanNet++ v2, MPSD, BlendedMVS, TartanAirV2-WB,
# UnrealStereo4K and Spring: 2 to 4 views at 512x288, 100 epochs. Uses 8x 80GB
# GPUs with 24 images per GPU.
#
# Usage: bash scripts/train_six_datasets.sh <num_gpus> <data_root> <metadata_dir> [hydra overrides]

NUM_GPUS=$1
DATA_ROOT=$2
METADATA_DIR=$3
export HYDRA_FULL_ERROR=1

torchrun --nproc_per_node ${NUM_GPUS} \
    scripts/train.py \
    machine.root_data_dir=${DATA_ROOT} \
    machine.mapanything_dataset_metadata_dir=${METADATA_DIR} \
    model=genmap_14b \
    dataset=six_datasets_4v_512 \
    loss=overall_loss_weigh_pm_higher \
    train_params.epochs=100 \
    train_params.warmup_epochs=5 \
    train_params.keep_freq=10 \
    train_params.max_num_of_imgs_per_gpu=24 \
    hydra.run.dir=experiments/genmap_14b_six_datasets \
    "${@:4}"
