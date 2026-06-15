#!/bin/bash

# Run
# export MESA_GL_VERSION_OVERRIDE=4.1
# 排除 /usr/local/lib 中的 LLVM/Clang 库
export LD_PRELOAD=/lib/x86_64-linux-gnu/libLLVM.so.18.1
# export LD_PRELOAD=
export TF_ENABLE_ONEDNN_OPTS=0
export OMP_NUM_THREADS=1
export TORCH_NCCL_BLOCKING_WAIT=1
export NCCL_BLOCKING_WAIT=1
export NCCL_DEBUG=WARN          # 启用 NCCL 调试信息
export NCCL_P2P_DISABLE=1        # 禁用 P2P 直连通信
export NCCL_IB_DISABLE=1         # 关闭 InfiniBand
export NCCL_SHM_DISABLE=1        # 禁用共享内存
export NCCL_LAUNCH_MODE=PARALLEL # 避免 NCCL 死锁
unset DISPLAY
export PYOPENGL_PLATFORM=osmesa
# export EGL_DEVICE_ID=0
# emu_hub=$1
emu_hub="/mnt/storage/users/liangyiwen/infin_models/UD-VLA-fix-attn-baseline/checkpoint-21000"
PROJECT_ROOT="/mnt/storage/users/liangyiwen/projects/UD-VLA"
VQ_HUB="${PROJECT_ROOT}/pretrain/Emu3-Stage1"
VISION_HUB="${PROJECT_ROOT}/pretrain/Emu3-VisionTokenizer"
# emu_hub="/data/user/wsong890/user68/project/UniVLA/logs/UNIVLA_CALVIN_ABCD_VIDEO_BS64_24k_I2IA_mi_0905/checkpoint-24000" 

export PYTHONPATH=/mnt/storage/users/liangyiwen/projects/UD-VLA-fix-attn/reference/RoboVLMs:/mnt/storage/users/liangyiwen/projects/UD-VLA-fix-attn/reference/Emu3:$PYTHONPATH

export CUDA_VISIBLE_DEVICES=6,7
GPUS_PER_NODE=2

torchrun --nnodes=1 --nproc_per_node=$GPUS_PER_NODE --master_port=6094 eval/calvin/evaluate_ddp-emu.py \
--emu_hub $emu_hub \
--vq_hub ${VQ_HUB} \
--vision_hub ${VISION_HUB} \
--dataset_path /mnt/storage/users/liangyiwen/datasets/calvin/dataset/task_ABCD_D \
--dis_i2a \
--steps 72 \
--CACHE_ROOT  /mnt/storage/users/liangyiwen/projects/UD-VLA-fix-attn/calvin_eval_fix_attn_bsline/21000 \
> /mnt/storage/users/liangyiwen/projects/UD-VLA-fix-attn/logs/calvin/abcd_d_dis_72steps_fix_attn_0614_bsline_21000step_2.log 2>&1 
# --debug \
