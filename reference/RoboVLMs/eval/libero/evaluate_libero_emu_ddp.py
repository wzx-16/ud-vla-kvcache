"""
Evaluate RoboVLMs-CoT via LIBERO Benchmark
"""
import traceback
import argparse
import json
import logging
import math
from pathlib import Path
import time
import sys
sys.path.insert(0, Path(__file__).absolute().parents[2].as_posix())
# sys.path.append("/data/user/wsong890/user68/project/UniVLA/reference")
# from robovlms.utils.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict
# import debugpy
# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9502))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass
import os
import cv2
import numpy as np
from PIL import Image



from pytorch_lightning import seed_everything
import torch
import torch.distributed as dist
# from robovlms.utils.config_utils import load_config

from model_wrapper_emu import EmuVLAModel, EmuVLAModel_i_ia_dis, EmuVLAModel_i_ia_dis_2stage, EmuVLAModel_i_ia_dis_2phase_decoupled_capped
from libero_utils import save_rollout_gif, get_libero_image, get_episode_length, get_libero_wrist_image, quat2axisangle
from libero_utils import get_libero_dummy_action, get_libero_env
from libero.libero import benchmark

logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s - %(name)s - %(levelname)s - %(message)s]"
)
logger = logging.getLogger(__name__)

def world_info_from_env():
    local_rank = 0
    for v in (
        "LOCAL_RANK",
        "MPI_LOCALRANKID",
        "SLURM_LOCALID",
        "OMPI_COMM_WORLD_LOCAL_RANK",
    ):
        if v in os.environ:
            local_rank = int(os.environ[v])
            break
    global_rank = 0
    for v in ("RANK", "PMI_RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        if v in os.environ:
            global_rank = int(os.environ[v])
            break
    world_size = 1
    for v in ("WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE"):
        if v in os.environ:
            world_size = int(os.environ[v])
            break

    return local_rank, global_rank, world_size

def render_device_from_env():
    explicit_render_device = os.environ.get("MUJOCO_EGL_DEVICE_ID") or os.environ.get("EGL_VISIBLE_DEVICES")
    if explicit_render_device:
        return explicit_render_device.split(",")[0].strip()

    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible_devices:
        devices = [d.strip() for d in cuda_visible_devices.split(",") if d.strip()]
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if devices:
            return devices[local_rank] if local_rank < len(devices) else devices[0]

    return os.environ["LOCAL_RANK"]

def setup():
    dist.init_process_group(backend="nccl")
    render_device = render_device_from_env()
    os.environ["EGL_VISIBLE_DEVICES"] = os.environ.get("EGL_VISIBLE_DEVICES", render_device)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = os.environ.get("MUJOCO_EGL_DEVICE_ID", render_device)
    logger.info(f"LOCAL_RANK: {os.environ['LOCAL_RANK']}")
    logger.info(f"EGL_VISIBLE_DEVICES: {os.environ['EGL_VISIBLE_DEVICES']}")
    logger.info(f"MUJOCO_EGL_DEVICE_ID: {os.environ['MUJOCO_EGL_DEVICE_ID']}")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def evaluate(
    model,
    model_name=None,
    debug=False,
    resize_size=256,
    num_trials_per_task=50,
    num_steps_wait=10,
    max_tasks=None,
    local_log_dir=None,
    task_suite_name="libero_object",
    local_rank=0,
    world_size=1,
):
    # Initialize Local Logging
    run_id = f"{task_suite_name}-{world_size}-{local_rank}"
    os.makedirs(local_log_dir, exist_ok=True)
    local_log_filepath = os.path.join(local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    logger.info(f"Logging to local log file: {local_log_filepath}")

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logger.info(f"Task suite: {task_suite_name}")
    log_file.write(f"Task suite: {task_suite_name}\n")
    EP_LEN = get_episode_length(task_suite_name)

    # Start evaluation
    total_episodes, total_successes = 0, 0
    task_successes_dict = {}
    task_limit = num_tasks_in_suite if max_tasks is None else min(max_tasks, num_tasks_in_suite)
    for task_id in range(task_limit):
        # Get task
        task = task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = get_libero_env(task, resolution=256)
        task_episodes, task_successes = 0, 0
        logger.info(f"\nTask: {task_description}")
        log_file.write(f"\nTask: {task_description}\n")
        #构建0到num_trials_per_task的列表
        episode_indices = list(range(num_trials_per_task))
        episode_indices=episode_indices[local_rank::world_size]

        for episode_idx in episode_indices:
            # logger.info(f"Starting episode {episode_idx}...")
            env.reset()
            model.reset()

            obs = env.set_init_state(initial_states[episode_idx])

            t = 0
            replay_images = []

            if model.use_cot:
                thought = [""]

            # Start episodes
            print(f"Starting episode {episode_idx + 1}...")
            log_file.write(f"Starting episode {episode_idx + 1}...\n")
            action_counter = 0
            while t < EP_LEN + num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < num_steps_wait:
                        obs, reward, done, info = env.step(get_libero_dummy_action())
                        t += 1
                        continue

                    # Prepare observation
                    observation, img = prepare_observation(obs, resize_size)
                    replay_images.append(img)
                    
                    if model.use_cot:#text cot
                        # Create a white background for the text
                        text_img = (
                            np.ones((img.shape[0], 1000, 3), dtype=np.uint8) * 255
                        )
                        # Split thought into multiple lines
                        lines = thought[0].replace("@", "\n").split("\n")
                        # Add text lines
                        for i, line in enumerate(lines):
                            cv2.putText(
                                text_img,
                                line,
                                (10, 30 + i * 20),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 0, 0),
                                1,
                            )
                        # Concatenate original image with text image
                        img = np.concatenate((img, text_img), axis=1)
                        # Save a sample image for debugging
                        # cv2.imwrite("sample_cot_image.png", img)

                    if action_counter == 0:
                        if model.use_cot:
                            action, thought = model.step(obs_img, task_description)
                        else:
                            action = model.step(observation, task_description)
                            # from PIL import Image
                            # Image.fromarray(img).save(f"img_{t}_{action_counter}.png")
                            # Image.fromarray(observation['wrist_image']).save(f"wrist_{t}_{action_counter}.png")

                        action_counter = action.shape[0]

                    
                    # logger.info(f"Action: {action.shape}")
                    step_action = action[-action_counter]
                    obs, reward, done, info = env.step(step_action.tolist())
                    action_counter -= 1
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    print(f"Caught exception: {e}")
                    log_file.write(f"Caught exception: {e}\n")
                    traceback.print_exc()
                    break

            task_episodes += 1
            total_episodes += 1

            # Save a replay video of the episode
            logger.info(f"Num of Steps: {len(replay_images)}")
            if debug and len(replay_images) > 0:
                gif_dir = os.path.join(local_log_dir, "videos-{}".format(run_id))
                if not os.path.exists(gif_dir):
                    os.makedirs(gif_dir, exist_ok=True)
                gif_path = f"Episodes{total_episodes}_{str(done)}.gif"
                gif_path = os.path.join(gif_dir, gif_path)
                save_rollout_gif(replay_images, gif_path, fps=15)

            # Log current results
            logger.info(f"Success: {done}")
            logger.info(f"# episodes completed so far: {total_episodes}")
            logger.info(
                f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)"
            )
            log_file.write(f"Success: {done}\n")
            log_file.write(f"# episodes completed so far: {total_episodes}\n")
            log_file.write(
                f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)\n"
            )
            if hasattr(model, "kv_cache_hits"):
                kv_msg = (
                    f"KV cache hits/misses: {model.kv_cache_hits}/{model.kv_cache_misses}; "
                    f"cached_prefix_tokens={model.kv_cache_prefix_tokens}; "
                    f"suffix_tokens={model.kv_cache_suffix_tokens}"
                )
                if hasattr(model, "action_kv_cache_hits"):
                    kv_msg += (
                        f"; action_cache_hits/misses={model.action_kv_cache_hits}/{model.action_kv_cache_misses}; "
                        f"action_cached_prefix_tokens={model.action_kv_cache_prefix_tokens}; "
                        f"action_suffix_tokens={model.action_kv_cache_suffix_tokens}"
                    )
                if getattr(model, "use_dllm_cache", False):
                    kv_msg += (
                        f"; dllm_cache refreshes/skips={model.dllm_cache_refreshes}/{model.dllm_cache_skips}"
                        f"; phase1={model.dllm_cache_phase1_refreshes}/{model.dllm_cache_phase1_skips}"
                        f"; phase2={model.dllm_cache_phase2_refreshes}/{model.dllm_cache_phase2_skips}"
                        f" (interval={model.dllm_refresh_interval}, transfer_ratio={getattr(model, 'dllm_transfer_ratio', 0)})"
                    )
                logger.info(kv_msg)
                log_file.write(kv_msg + "\n")
            log_file.flush()

        # Log final results
        logger.info(
            f"Current task success rate: {float(task_successes) / float(task_episodes)}"
        )
        logger.info(
            f"Current total success rate: {float(total_successes) / float(total_episodes)}"
        )
        log_file.write(
            f"Current task success rate: {float(task_successes) / float(task_episodes)}\n"
        )
        log_file.write(
            f"Current total success rate: {float(total_successes) / float(total_episodes)}\n"
        )
        log_file.flush()
        task_successes_dict[task_description] = float(task_successes) / float(task_episodes)
    log_file.write(f"Task successes dict: {task_successes_dict}\n")
    for k in sorted(task_successes_dict):
        v = task_successes_dict[k]
        # 若是数值就按三位小数打印，否则原样
        if isinstance(v, (int, float)):
            log_file.write(f"  {k}: {v:.3f}\n")
        else:
            log_file.write(f"  {k}: {v}\n")
    log_file.close()

def prepare_observation(obs, resize_size):
    """Prepare observation for policy input."""
    # Get preprocessed images
    img = get_libero_image(obs)
    wrist_img = get_libero_wrist_image(obs)

    # Prepare observations dict
    observation = {
        "full_image": img,
        "wrist_image": wrist_img,
        "state": np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ),
    }

    return observation, img 

def parser_args():
    seed_everything(0, workers=True)  # type:ignore
    parser = argparse.ArgumentParser(
        description="Evaluate a trained model on multistep sequences with language goals."
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print debug info and visualize environment.",
    )

    # yaml_path takes the highest priority, then the log_dir, finally the config_path
    parser.add_argument(
        "--config_path", type=str, default=None, help="path to the config file"
    )
    parser.add_argument(
        "--is_pt_config",
        action="store_true",
        help="whether the specified config path is a pretrain config file.",
    )

    parser.add_argument(
        "--ckpt_dir",
        type=str,
        nargs="+",
        default="",
        help="checkpoint directory of the training",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default=None,
        help="checkpoint directory of the training",
    )
    parser.add_argument(
        "--ckpt_idx", type=int, default=-1, help="which ckpt is going to be evaluated"
    )
    parser.add_argument("--emu_hub", type=str, default="")
    parser.add_argument("--vq_hub", type=str, default="/mnt/storage/users/liangyiwen/projects/UD-VLA/pretrain/Emu3-Stage1")
    parser.add_argument("--vision_hub", type=str, default="/mnt/storage/users/liangyiwen/projects/UD-VLA/pretrain/Emu3-VisionTokenizer")
    parser.add_argument(
        "--task_suite_name",
        type=str,
        choices=[
            "libero_spatial",
            "libero_object",
            "libero_goal",
            "libero_10",
            "libero_90",
        ],
        help="select evaluate LIBREO TASK SUITE",
    )
    parser.add_argument("--device_id", default=0, type=int, help="CUDA device")
    parser.add_argument("--no_cache", action="store_true")
    parser.add_argument("--debug_model", action="store_true")
    parser.add_argument("--no_nccl", action="store_true")
    parser.add_argument("--no_action_ensemble", action="store_true")
    parser.add_argument('--cache_root', type=str, default="/share/project/yuqi.wang/UniVLA/logs/libero",
                        help="Root directory to store cache/logs.")
    parser.add_argument("--dis_i2a", action="store_true")
    parser.add_argument("--dis_i2a_2stage", action="store_true")
    parser.add_argument("--steps", type=int, default=72)
    parser.add_argument("--use_norm_single", action="store_true")
    parser.add_argument("--action_tokenizer", type=str, default=None)
    parser.add_argument("--window_size", type=int, default=1)
    parser.add_argument("--action_chunk", type=int, default=10)
    parser.add_argument("--max_action_len", type=int, default=70)
    parser.add_argument("--use_vote_ensemble", default=False, type=lambda x: str(x).lower() in ["true", "1", "yes"], help="Enable vote ensemble (use last denoising step if False)")
    parser.add_argument("--dis_i2a_2phase_decoupled_capped", action="store_true")
    parser.add_argument("--image_steps_phase1", default=32, type=int, help="Phase 1 steps (image denoising only)")
    parser.add_argument("--image_cap_ratio", default=0.5, type=float, help="max ratio of image tokens to reveal")
    parser.add_argument("--action_noise_schedule", default="cosine", type=str,
            help="Mask schedule for the phase-2 action region: cosine|linear|pow{K}|sigmoid|custom. "
                 "custom uses 2 tokens/step for the first 30 of 40 phase-2 steps, then 1 token/step. "
                 "pow with K<1 (e.g. pow0.5, pow0.75) front-loads reveals to match FAST's low->high frequency token order.")
    parser.add_argument(
        "--remdm_strategy",
        default="none",
        choices=["none", "cap", "rescale", "confidence", "loop"],
        help=(
            "Training-free ReMDM posterior for phase-2 action tokens. "
            "'none' preserves the original MaskGIT-style sampler. "
            "'loop' keeps the confidence-ordered MaskGIT reveal and adds a "
            "fixed-count lowest-confidence remask loop (paper App. D.4); "
            "the first EOA and its tail are frozen once committed."
        ),
    )
    parser.add_argument(
        "--remdm_loop_k",
        default=2,
        type=int,
        help=(
            "ReMDM 'loop' strategy: how many of the lowest-confidence "
            "committed action tokens are remasked per phase-2 step."
        ),
    )
    parser.add_argument(
        "--remdm_loop_tail_freeze",
        default=3,
        type=int,
        help=(
            "ReMDM 'loop' strategy: number of final phase-2 steps during "
            "which remasking is disabled, so late remasks keep reveal steps "
            "behind them (>= 2 recommended)."
        ),
    )
    parser.add_argument(
        "--remdm_loop_start_step",
        default=0,
        type=int,
        help=(
            "ReMDM 'loop' strategy: first phase-2 step at which remasking "
            "may occur, so the reveal schedule commits an undisturbed "
            "backbone first. The loop window is [start_step, phase2_steps - "
            "tail_freeze); 0 preserves the previous behavior."
        ),
    )
    parser.add_argument(
        "--remdm_eta",
        default=0.05,
        type=float,
        help=(
            "ReMDM remasking strength in [0, 1]: eta_cap for 'cap' and "
            "eta_rescale for 'rescale'. The confidence strategy follows the "
            "paper and does not use eta."
        ),
    )
    parser.add_argument(
        "--remdm_temperature",
        default=1.0,
        type=float,
        help="Positive softmax temperature used by the ReMDM action denoiser.",
    )
    parser.add_argument(
        "--remdm_temperature_end",
        default=None,
        type=float,
        help=(
            "Anneal the phase-2 action logits temperature from "
            "--remdm_temperature down (or up) to this value across phase-2 "
            "steps. Unset keeps the constant-temperature behavior. With "
            "--remdm_temperature_anneal step (default) the switch happens at "
            "the frozen tail (phase2_steps - remdm_loop_tail_freeze): explore "
            "while the loop can still repair commits, sharpen once commits "
            "are final (non-loop strategies reuse the same boundary). "
            "'linear' ramps evenly across all phase-2 steps."
        ),
    )
    parser.add_argument(
        "--remdm_temperature_anneal",
        default="step",
        choices=["step", "linear"],
        help="Schedule shape used by --remdm_temperature_end.",
    )
    parser.add_argument(
        "--action_argmax",
        action="store_true",
        help=(
            "Greedy (argmax) decoding for phase-2 action tokens instead of "
            "multinomial sampling. Image sampling and the RNG stream are "
            "unchanged. Works with any --remdm_strategy; with it enabled, "
            "--remdm_temperature no longer changes which tokens are sampled "
            "(it still shapes the confidence used for reveal ordering and "
            "loop remasking)."
        ),
    )
    parser.add_argument(
        "--smc_particles",
        default=1,
        type=int,
        help=(
            "Self-rewarding SMC particles for phase-2 action denoising "
            "(arXiv:2602.01849). 1 disables particle sampling; N>1 forks the "
            "phase-1 result into N parallel trajectories, weights each by "
            "the accumulated log confidence of its committed action tokens, "
            "resamples ancestors when ESS collapses, and executes the "
            "max-weight particle's actions. Paper default is 4."
        ),
    )
    parser.add_argument(
        "--smc_resample_threshold",
        default=0.5,
        type=float,
        help=(
            "Adaptive-resampling trigger: resample ancestors when "
            "ESS < threshold * particles. In (0, 1]; 0.5 follows the paper."
        ),
    )
    parser.add_argument(
        "--smc_action_temperature",
        default=1.0,
        type=float,
        help=(
            "Positive logits temperature for phase-2 action candidates when "
            "SMC is active (applied independently of --remdm_temperature)."
        ),
    )
    parser.add_argument(
        "--smc_resample_interval",
        default=1,
        type=int,
        help=(
            "Check the ESS resampling trigger only every K phase-2 steps. "
            "1 checks every step; larger values approximate the paper's "
            "per-block cadence and preserve particle diversity when few "
            "action tokens commit per step."
        ),
    )
    parser.add_argument(
        "--smc_weight_mode",
        default="commit",
        choices=["commit", "state", "blend", "latest"],
        help=(
            "SMC importance-weight source. 'commit' accumulates token "
            "confidence at commit time (SR-SMC Eq. 13). 'state' uses the "
            "potential ratio of the model's CURRENT likelihood of all "
            "committed executed-span action tokens. 'blend' mixes both "
            "(see --smc_blend_alpha). 'latest' keeps a per-position swap "
            "ledger: remask debits the old commit confidence and re-commit "
            "credits the fresh one, so repairs replace history instead of "
            "accumulating. Same compute for all."
        ),
    )
    parser.add_argument(
        "--smc_blend_alpha",
        default=0.5,
        type=float,
        help=(
            "Weight of the commit-time component in --smc_weight_mode blend "
            "(in [0, 1]; 1.0 behaves like 'commit', 0.0 like 'state')."
        ),
    )
    parser.add_argument(
        "--smc_hole_debit",
        default="recommit",
        choices=["recommit", "remask"],
        help=(
            "smc_weight_mode=latest only: when a remasked token's old commit "
            "confidence leaves the particle weight. 'recommit' holds it "
            "until the slot re-commits (atomic swap; holes carry their "
            "liability); 'remask' debits immediately (removal of a bad "
            "token counts as an instant improvement). Final selection is "
            "identical; only intermediate resampling weights differ."
        ),
    )
    parser.add_argument(
        "--smc_shared_image",
        action="store_true",
        help=(
            "Share one future-image denoise trajectory across all SMC "
            "particles and batch only the [BOA + action] rows per particle. "
            "Semantically valid because the blockwise mask never lets image "
            "queries attend action keys, so the image denoise is "
            "action-independent; per-particle image divergence in the "
            "default mode is pure RNG noise. Cuts the phase-2 batched work "
            "from 817xN rows to 747 + 70xN and removes the 'image luck' "
            "confound from cross-particle weights. Requires the prefix KV "
            "cache."
        ),
    )
    parser.add_argument(
        "--use_dllm_cache",
        action="store_true",
        help="Deprecated compatibility alias for --use_dllm_cache_phase2.",
    )
    parser.add_argument(
        "--use_dllm_cache_phase1",
        action="store_true",
        help="Enable dLLM feature caching during phase-1 image-only denoising.",
    )
    parser.add_argument(
        "--use_dllm_cache_phase2",
        action="store_true",
        help="Enable dLLM feature caching during phase-2 joint denoising.",
    )
    parser.add_argument("--dllm_refresh_interval", default=4, type=int, help="Run a full refresh every N local iterations in each cached phase.")
    parser.add_argument("--dllm_transfer_ratio", default=0.25, type=float, help="V-verify adaptive partial update: fraction of image rows refreshed on cached steps (dLLM transfer ratio).")
    parser.add_argument("--ensemble_mode", default="lasthalf_maxgap",
            choices=["topk", "lasthalf_maxgap", "topk_dtw", "lasthalf_maxgap_dtw"],
            help="vote-ensemble cluster selection + distance: *_dtw variants use DTW instead of Euclidean")
    parser.add_argument("--ensemble_topk", default=5, type=int,
        help="k for ensemble_mode=topk (clamped to K)")
    parser.add_argument("--debug_image", default=False, type=bool, help="Save debug images (input and reconstructed output)")
    parser.add_argument("--disable_kv_cache", action="store_true", help="Disable KV cache and vision-tokenizer offload for baseline timing.")
    parser.add_argument(
        "--disable_action_tail_removal",
        action="store_true",
        help="Keep action-tail tokens in phase-1 image-only forward passes.",
    )
    parser.add_argument("--num_trials_per_task", type=int, default=50, help="Number of LIBERO initial states to evaluate per task.")
    parser.add_argument("--num_steps_wait", type=int, default=10, help="Number of initial no-op simulator steps.")
    parser.add_argument("--max_tasks", type=int, default=None, help="Optional cap on the number of LIBERO tasks to evaluate.")
    args = parser.parse_args()
    dllm_phase1_requested = args.use_dllm_cache_phase1
    dllm_phase2_requested = args.use_dllm_cache_phase2 or args.use_dllm_cache
    dllm_requested = dllm_phase1_requested or dllm_phase2_requested
    if args.dllm_refresh_interval < 1:
        parser.error("--dllm_refresh_interval must be at least 1")
    if not 0.0 <= args.dllm_transfer_ratio <= 1.0:
        parser.error("--dllm_transfer_ratio must be in [0, 1]")
    if not 0.0 <= args.remdm_eta <= 1.0:
        parser.error("--remdm_eta must be in [0, 1]")
    if not math.isfinite(args.remdm_temperature) or args.remdm_temperature <= 0.0:
        parser.error("--remdm_temperature must be finite and positive")
    if args.remdm_loop_k < 1:
        parser.error("--remdm_loop_k must be >= 1")
    if args.remdm_loop_tail_freeze < 1:
        parser.error("--remdm_loop_tail_freeze must be >= 1")
    if args.remdm_loop_start_step < 0:
        parser.error("--remdm_loop_start_step must be >= 0")
    remdm_requested = args.remdm_strategy != "none"
    if remdm_requested and not args.dis_i2a_2phase_decoupled_capped:
        parser.error(
            "--remdm_strategy requires --dis_i2a_2phase_decoupled_capped"
        )
    if args.remdm_temperature_end is not None:
        if (
            not math.isfinite(args.remdm_temperature_end)
            or args.remdm_temperature_end <= 0.0
        ):
            parser.error("--remdm_temperature_end must be finite and positive")
        if not remdm_requested:
            parser.error(
                "--remdm_temperature_end requires an active --remdm_strategy"
            )
    if args.action_argmax and not args.dis_i2a_2phase_decoupled_capped:
        parser.error(
            "--action_argmax requires --dis_i2a_2phase_decoupled_capped"
        )
    if dllm_requested and not args.dis_i2a_2phase_decoupled_capped:
        parser.error(
            "dLLM cache flags require --dis_i2a_2phase_decoupled_capped"
        )
    if remdm_requested and dllm_requested:
        parser.error(
            "ReMDM currently supports the normal denoiser (with or without "
            "prefix KV cache), but not dLLM feature-cache steps"
        )
    if remdm_requested and not 0 <= args.image_steps_phase1 < args.steps:
        parser.error(
            "ReMDM requires 0 <= --image_steps_phase1 < --steps"
        )
    if args.smc_particles < 1:
        parser.error("--smc_particles must be >= 1")
    smc_requested = args.smc_particles > 1
    if smc_requested and not args.dis_i2a_2phase_decoupled_capped:
        parser.error(
            "--smc_particles > 1 requires --dis_i2a_2phase_decoupled_capped"
        )
    if smc_requested and dllm_requested:
        parser.error(
            "--smc_particles > 1 does not support the dLLM feature cache yet"
        )
    if smc_requested and args.remdm_strategy not in ("none", "loop"):
        parser.error(
            "--smc_particles > 1 supports --remdm_strategy none or loop only"
        )
    if smc_requested and args.use_vote_ensemble:
        parser.error(
            "--smc_particles > 1 and --use_vote_ensemble are mutually exclusive"
        )
    if smc_requested and not 0 <= args.image_steps_phase1 < args.steps:
        parser.error(
            "--smc_particles > 1 requires 0 <= --image_steps_phase1 < --steps"
        )
    if not 0.0 < args.smc_resample_threshold <= 1.0:
        parser.error("--smc_resample_threshold must be in (0, 1]")
    if args.smc_resample_interval < 1:
        parser.error("--smc_resample_interval must be >= 1")
    if args.smc_shared_image and not smc_requested:
        parser.error("--smc_shared_image requires --smc_particles > 1")
    if args.smc_shared_image and args.disable_kv_cache:
        parser.error("--smc_shared_image requires the prefix KV cache")
    if not 0.0 <= args.smc_blend_alpha <= 1.0:
        parser.error("--smc_blend_alpha must be in [0, 1]")
    if (
        not math.isfinite(args.smc_action_temperature)
        or args.smc_action_temperature <= 0.0
    ):
        parser.error("--smc_action_temperature must be finite and positive")
    if dllm_phase1_requested and not 0 < args.image_steps_phase1 <= args.steps:
        parser.error(
            "--use_dllm_cache_phase1 requires "
            "0 < --image_steps_phase1 <= --steps"
        )
    if dllm_phase2_requested and not 0 <= args.image_steps_phase1 < args.steps:
        parser.error(
            "--use_dllm_cache_phase2 requires "
            "0 <= --image_steps_phase1 < --steps"
        )
    if args.use_dllm_cache:
        print(
            "[dllm-cache] --use_dllm_cache is a compatibility alias for "
            "--use_dllm_cache_phase2",
            flush=True,
        )
    if dllm_requested and args.disable_kv_cache:
        print(
            "[dllm-cache] prefix KV cache is disabled; using the normal uncached path",
            flush=True,
        )
    return args


def main():
    args = parser_args()

    setup()

    CACHE_ROOT = args.cache_root
    os.makedirs(CACHE_ROOT, exist_ok=True)

    # eval_log_dir = os.path.join(CACHE_ROOT, 'eval')
    # os.makedirs(eval_log_dir, exist_ok=True)
    eval_log_dir = CACHE_ROOT
    
    # logger.info(f"args.use_norm_all: {args.use_norm_all}")
    args.local_rank, args.rank, args.world_size = world_info_from_env()
    if args.dis_i2a_2stage:
        model = EmuVLAModel_i_ia_dis_2stage(
            emu_hub=args.emu_hub,
            vq_hub=args.vq_hub,
            vision_hub=args.vision_hub,
            device=torch.device("cuda"),
            denoise_steps=args.steps,
            use_norm_single=args.use_norm_single,
            fast_path=args.action_tokenizer,
            action_chunk=args.action_chunk,
            max_action_len=args.max_action_len,
            use_kv_cache=not args.disable_kv_cache,
        )
    elif args.dis_i2a:
        model = EmuVLAModel_i_ia_dis(
            emu_hub=args.emu_hub,
            vq_hub=args.vq_hub,
            vision_hub=args.vision_hub,
            device=torch.device("cuda"),
            window_size=args.window_size,
            denoise_steps=args.steps,
            use_norm_single=args.use_norm_single,
            fast_path=args.action_tokenizer,
            action_chunk=args.action_chunk,
            max_action_len=args.max_action_len,
        )
    elif args.dis_i2a_2phase_decoupled_capped:
        model = EmuVLAModel_i_ia_dis_2phase_decoupled_capped(
            emu_hub=args.emu_hub,
            vq_hub=args.vq_hub,
            vision_hub=args.vision_hub,
            device=torch.device("cuda"),
            window_size=args.window_size,
            fast_path=args.action_tokenizer,
            use_norm_single=args.use_norm_single,
            action_chunk=args.action_chunk,
            max_action_len=args.max_action_len,
            steps=args.steps,
            image_steps_phase1=args.image_steps_phase1,
            image_cap_ratio=args.image_cap_ratio,
            action_noise_schedule=args.action_noise_schedule,
            remdm_strategy=args.remdm_strategy,
            remdm_eta=args.remdm_eta,
            remdm_temperature=args.remdm_temperature,
            remdm_temperature_end=args.remdm_temperature_end,
            remdm_temperature_anneal=args.remdm_temperature_anneal,
            remdm_loop_k=args.remdm_loop_k,
            remdm_loop_tail_freeze=args.remdm_loop_tail_freeze,
            remdm_loop_start_step=args.remdm_loop_start_step,
            action_argmax=args.action_argmax,
            smc_particles=args.smc_particles,
            smc_resample_threshold=args.smc_resample_threshold,
            smc_action_temperature=args.smc_action_temperature,
            smc_resample_interval=args.smc_resample_interval,
            smc_weight_mode=args.smc_weight_mode,
            smc_blend_alpha=args.smc_blend_alpha,
            smc_hole_debit=args.smc_hole_debit,
            smc_shared_image=args.smc_shared_image,
            debug_image=args.debug_image,
            use_vote_ensemble=args.use_vote_ensemble,
            ensemble_mode=args.ensemble_mode,
            ensemble_topk=args.ensemble_topk,
            use_kv_cache=not args.disable_kv_cache,
            remove_action_tail=not args.disable_action_tail_removal,
            use_dllm_cache=args.use_dllm_cache,
            use_dllm_cache_phase1=args.use_dllm_cache_phase1,
            use_dllm_cache_phase2=args.use_dllm_cache_phase2,
            dllm_refresh_interval=args.dllm_refresh_interval,
            dllm_transfer_ratio=args.dllm_transfer_ratio,
        )

    else:
        model = EmuVLAModel(
            emu_hub=args.emu_hub,
            vq_hub=args.vq_hub,
            vision_hub=args.vision_hub,
            device=torch.device("cuda")
        )

    # sr_path = os.path.join(eval_log_dir, f"success_rate_libero.txt")
    # result_path = os.path.join(
    #     eval_log_dir, f"results_calvin_rand-{args.rank}.json"
    # )
    # cache_file = os.path.join(eval_log_dir, f"meta_info.json")

    # if not args.no_cache and args.local_rank == 0:
    #     if os.path.exists(cache_file):
    #         os.remove(cache_file)
    #     with open(cache_file, "w") as f:
    #         _info = {
    #             "eval_sr_path": sr_path,
    #             "eval_result_path": result_path,
    #             "eval_log_dir": eval_log_dir,
    #         }
    #         json.dump(_info, f, indent=2)

    evaluate(
        model,
        task_suite_name=args.task_suite_name,
        local_log_dir=eval_log_dir,
        num_trials_per_task=args.num_trials_per_task,
        num_steps_wait=args.num_steps_wait,
        max_tasks=args.max_tasks,
        debug=args.debug,
        local_rank=args.local_rank,
        world_size=args.world_size,
    )

    ddp_initialized = dist.is_available() and dist.is_initialized()
    metrics_rank = dist.get_rank() if ddp_initialized else args.rank
    metrics_world_size = dist.get_world_size() if ddp_initialized else 1

    local_inference_time = [float(x) for x in model.inference_time]
    if ddp_initialized and metrics_world_size > 1:
        gathered_inference_time = [None] * metrics_world_size
        dist.all_gather_object(gathered_inference_time, local_inference_time)
        inference_time = [
            value
            for rank_values in gathered_inference_time
            for value in rank_values
        ]
    else:
        inference_time = local_inference_time

    remdm_remasks = None
    remdm_unmasks = None
    if hasattr(model, "remdm_strategy"):
        remdm_remasks = int(model.remdm_remasks)
        remdm_unmasks = int(model.remdm_unmasks)
        if ddp_initialized and metrics_world_size > 1:
            collective_device = (
                torch.device("cuda", torch.cuda.current_device())
                if str(dist.get_backend()).lower() == "nccl"
                else torch.device("cpu")
            )
            remdm_counts = torch.tensor(
                [remdm_remasks, remdm_unmasks],
                dtype=torch.long,
                device=collective_device,
            )
            dist.all_reduce(remdm_counts, op=dist.ReduceOp.SUM)
            remdm_remasks, remdm_unmasks = [
                int(value) for value in remdm_counts.cpu().tolist()
            ]

    smc_resamples = None
    smc_phase2_steps = None
    if hasattr(model, "smc_particles"):
        smc_resamples = int(model.smc_resamples)
        smc_phase2_steps = int(model.smc_phase2_steps)
        if ddp_initialized and metrics_world_size > 1:
            collective_device = (
                torch.device("cuda", torch.cuda.current_device())
                if str(dist.get_backend()).lower() == "nccl"
                else torch.device("cpu")
            )
            smc_counts = torch.tensor(
                [smc_resamples, smc_phase2_steps],
                dtype=torch.long,
                device=collective_device,
            )
            dist.all_reduce(smc_counts, op=dist.ReduceOp.SUM)
            smc_resamples, smc_phase2_steps = [
                int(value) for value in smc_counts.cpu().tolist()
            ]

    if metrics_rank == 0:
        if inference_time:
            speed_mean = float(np.mean(inference_time))
            speed_min = float(np.min(inference_time))
            speed_max = float(np.max(inference_time))
        else:
            speed_mean = None
            speed_min = None
            speed_max = None
        print("speed_mean:", speed_mean)
        print("speed_min:", speed_min)
        print("speed_max:", speed_max)
        speed_info = {
            "speed_mean": speed_mean,
            "speed_min": speed_min,
            "speed_max": speed_max,
            "inference_time": inference_time,
        }
        if hasattr(model, "remove_action_tail"):
            speed_info["remove_action_tail"] = bool(model.remove_action_tail)
        if hasattr(model, "use_dllm_cache"):
            speed_info.update({
                "use_dllm_cache": bool(model.use_dllm_cache),
                "use_dllm_cache_phase1": bool(model.use_dllm_cache_phase1),
                "use_dllm_cache_phase2": bool(model.use_dllm_cache_phase2),
                "dllm_refresh_interval": int(model.dllm_refresh_interval),
                "dllm_transfer_ratio": float(model.dllm_transfer_ratio),
                "dllm_cache_refreshes": int(model.dllm_cache_refreshes),
                "dllm_cache_skips": int(model.dllm_cache_skips),
                "dllm_cache_phase1_refreshes": int(model.dllm_cache_phase1_refreshes),
                "dllm_cache_phase1_skips": int(model.dllm_cache_phase1_skips),
                "dllm_cache_phase2_refreshes": int(model.dllm_cache_phase2_refreshes),
                "dllm_cache_phase2_skips": int(model.dllm_cache_phase2_skips),
            })
        if hasattr(model, "remdm_strategy"):
            speed_info.update({
                "remdm_strategy": str(model.remdm_strategy),
                "remdm_eta": float(model.remdm_eta),
                "remdm_temperature": float(model.remdm_temperature),
                "remdm_temperature_end": (
                    None
                    if model.remdm_temperature_end is None
                    else float(model.remdm_temperature_end)
                ),
                "remdm_temperature_anneal": str(model.remdm_temperature_anneal),
                "remdm_loop_k": int(model.remdm_loop_k),
                "remdm_loop_tail_freeze": int(model.remdm_loop_tail_freeze),
                "remdm_loop_start_step": int(model.remdm_loop_start_step),
                "action_argmax": bool(model.action_argmax),
                "remdm_remasks": remdm_remasks,
                "remdm_unmasks": remdm_unmasks,
            })
        if hasattr(model, "smc_particles"):
            speed_info.update({
                "smc_particles": int(model.smc_particles),
                "smc_resample_threshold": float(model.smc_resample_threshold),
                "smc_action_temperature": float(model.smc_action_temperature),
                "smc_resample_interval": int(model.smc_resample_interval),
                "smc_weight_mode": str(model.smc_weight_mode),
                "smc_blend_alpha": float(model.smc_blend_alpha),
                "smc_hole_debit": str(model.smc_hole_debit),
                "smc_shared_image": bool(model.smc_shared_image),
                "smc_resamples": smc_resamples,
                "smc_phase2_steps": smc_phase2_steps,
            })
            print(
                "SMC resamples/phase-2 steps:",
                smc_resamples,
                smc_phase2_steps,
            )
        if hasattr(model, "kv_cache_hits"):
            speed_info.update({
                "use_kv_cache": bool(getattr(model, "use_kv_cache", False)),
                "kv_cache_hits": model.kv_cache_hits,
                "kv_cache_misses": model.kv_cache_misses,
                "kv_cache_prefix_tokens": model.kv_cache_prefix_tokens,
                "kv_cache_suffix_tokens": model.kv_cache_suffix_tokens,
            })
            if hasattr(model, "action_kv_cache_hits"):
                speed_info.update({
                    "action_kv_cache_hits": model.action_kv_cache_hits,
                    "action_kv_cache_misses": model.action_kv_cache_misses,
                    "action_kv_cache_prefix_tokens": model.action_kv_cache_prefix_tokens,
                    "action_kv_cache_suffix_tokens": model.action_kv_cache_suffix_tokens,
                })
                print("action_kv_cache_hits:", model.action_kv_cache_hits)
                print("action_kv_cache_misses:", model.action_kv_cache_misses)
            print("kv_cache_hits:", model.kv_cache_hits)
            print("kv_cache_misses:", model.kv_cache_misses)
        with open(os.path.join(eval_log_dir, "speed_info.json"), "w") as f:
            json.dump(speed_info, f)

    if not args.no_nccl and ddp_initialized:
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ["NCCL_BLOCKING_WAIT"] = "1"
    os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
    main()
