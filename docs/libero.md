# LIBERO Benchmark

[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) is a benchmark for studying knowledge transfer in multitask and lifelong robot learning problems. 

![](imgs/libero.png)

## Environment Setup
```shell
apt-get install libgl1-mesa-dri

cd reference/RoboVLMs

bash scripts/setup_libero.sh
```

Dataset download from [huggingface](https://huggingface.co/datasets/openvla/modified_libero_rlds).

## Dataset Preparation
```shell
# 1. process the dataset, we process all the LIBERO suites together
python tools/process/libero_process.py

# 2. extract the vq tokens, need to change the dataset & output path, without augmentation
bash scripts/tokenizer/extract_vq_emu3.sh 

# 3. pickle generation for training
python tools/pickle_gen/pickle_generation_libero.py\
  --dataset_path ./datasets/processed_data \
  --output_path ./datasets/processed_data/meta \
  --normalizer_path ./configs/normalizer_libero \
  --output_filename libero_all_norm.pkl
```

## Model Training
```shell
# default is one node training, recommend multi-node training.
bash scripts/simulator/libero/train_libero_video_i-ia_bid_mi.sh
```
> You can fine-tune the model on a single LIBERO environment after fine-tuning it on all environments. This typically yields an additional 1–5 percentage points of performance.


## Model Evaluation
```shell
cd reference/RoboVLMs

# 1 GPU inference, modify the {task_suite_name} for different tasks
bash scripts/libero/run_eval_libero_univla_dis_libero10_mutilgpu.sh 
```

### Training-free ReMDM action sampling

The two-phase DDP evaluator can use the exact ReMDM posterior from
[Wang et al.](https://arxiv.org/abs/2503.00307) for the 69 generated action
positions in phase 2. Image-token denoising and the image cap retain their
existing MaskGIT behavior. The action schedule is converted to ReMDM's clean
probability as `alpha = 1 - remaining_mask_ratio`.

The sampler is opt-in:

- `--remdm_strategy cap`: `sigma = min(remdm_eta, sigma_max)`
- `--remdm_strategy rescale`: `sigma = remdm_eta * sigma_max`
- `--remdm_strategy confidence`: remask in inverse proportion to the
  probability stored when each action token was last decoded
- `--remdm_strategy none` (default): preserve the original sampler

For the 40-step action phase in the standard 72/32 setup, start with the capped
sampler and sweep `--remdm_eta` around `0.05`:

```shell
cd /root/autodl-tmp/projects/ud-vla-kvcache/reference/RoboVLMs

env -u EGL_VISIBLE_DEVICES -u MUJOCO_EGL_DEVICE_ID \
  CUDA_VISIBLE_DEVICES=0,1,2,3 \
  LIBERO_ROOT=/root/autodl-tmp/projects/UD-VLA/reference/LIBERO \
  PYTHONPATH=/root/autodl-tmp/projects/UD-VLA/reference/LIBERO:${PYTHONPATH:-} \
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 \
  NUMBA_DISABLE_JIT=1 \
  torchrun --nproc_per_node=2 --master_addr=localhost --master_port=29612 \
  eval/libero/evaluate_libero_emu_ddp.py \
  --emu_hub /root/autodl-tmp/projects/ud-vla-kvcache/pretrain/UD-VLA_LIBERO \
  --vq_hub /root/autodl-tmp/projects/ud-vla-kvcache/pretrain/Emu3-Stage1 \
  --vision_hub /root/autodl-tmp/projects/ud-vla-kvcache/pretrain/Emu3-VisionTokenizer \
  --no_nccl --no_action_ensemble --task_suite_name libero_goal \
  --dis_i2a_2phase_decoupled_capped \
  --steps 72 --image_steps_phase1 32 --image_cap_ratio 1 \
  --disable_action_tail_removal \
  --remdm_strategy cap --remdm_eta 0.05 --remdm_temperature 1.0 \
  --cache_root /root/autodl-tmp/projects/ud-vla-kvcache/reference/RoboVLMs/results/libero_eval_goal_remdm/eval_20260721 \
  --action_tokenizer /root/autodl-tmp/projects/ud-vla-kvcache/pretrain/fast_libero_all_t10_s50
```

Prefix KV caching remains supported. ReMDM currently rejects
`--use_dllm_cache`, `--use_dllm_cache_phase1`, and
`--use_dllm_cache_phase2` because those feature-cache steps have a separate
token-transition implementation. Each run records the ReMDM configuration plus
cumulative `remdm_remasks` and `remdm_unmasks` in `speed_info.json`.
