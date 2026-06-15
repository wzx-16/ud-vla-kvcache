#!/bin/bash
# module load cuda/12.1
# export CUDA_VISIBLE_DEVICES=1
# export ARNOLD_WORKER_GPU=1
# export ARNOLD_WORKER_NUM=1
# export ARNOLD_ID=0
# export RANK=0

# export OMP_NUM_THREADS=16

# export MUJOCO_GL=glx

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
unset DISPLAY

ckpt_dir="//mnt/storage/users/liangyiwen/projects/UD-VLA/pretrain/UD-VLA_LIBERO"
steps=96
TIMESTAMP=$(date +%Y%m%d%H%M)
# GPUS_PER_NODE=$ARNOLD_WORKER_GPU

export CUDA_VISIBLE_DEVICES=0,1,2,3
torchrun --nproc_per_node=4 --master_addr="localhost" --master_port=29881 eval/libero/evaluate_libero_emu_ddp.py \
--emu_hub $ckpt_dir \
--no_nccl \
--no_action_ensemble \
--task_suite_name libero_spatial \
--dis_i2a \
--steps $steps \
--cache_root /mnt/storage/users/liangyiwen/projects/UD-VLA/reference/RoboVLMs/cache/libero_spatial_official/eval/${TIMESTAMP} \
--action_tokenizer /mnt/storage/users/liangyiwen/projects/UD-VLA/pretrain/fast_libero_all_t10_s50 \
> /mnt/storage/users/liangyiwen/projects/UD-VLA/logs/libero/eval_log/eval_libero_udvla_spatial_dis_${steps}steps_0514_new_norm_all_52000.log 2>&1 
# --debug
