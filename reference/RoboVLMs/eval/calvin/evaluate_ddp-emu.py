"""Evaluate the default decision transformer."""


# import debugpy
# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9502))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass
# import collections
# import collections.abc as _cabc
# for _name in ("Mapping", "MutableMapping", "Sequence"):
#     if not hasattr(collections, _name):
#         setattr(collections, _name, getattr(_cabc, _name))
import argparse
import json
import math
import logging
from pathlib import Path
import time
from collections import Counter, defaultdict, namedtuple
from moviepy.editor import ImageSequenceClip
import copy
from tqdm.auto import tqdm
import sys
import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.pop("DISPLAY", None)
import hydra
from omegaconf import OmegaConf
from termcolor import colored
import numpy as np
if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "complex_"):
    np.complex_ = np.complex128
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "complex"):
    np.complex = complex
if not hasattr(np, "bool"):
    np.bool = bool
sys.path.insert(0, Path(__file__).absolute().parents[2].as_posix())
import torch.multiprocessing as mp

# os.environ["PYOPENGL_PLATFORM"] = "osmesa"
import pyrender

def _disable_pyopengl_shader_validation():
    try:
        import OpenGL.GL.shaders as gl_shader_utils
    except Exception as exc:
        print(f"[opengl] shader validation patch skipped: {exc}", flush=True)
        return
    if getattr(gl_shader_utils.compileProgram, "_udvla_no_validate", False):
        return
    original_compile_program = gl_shader_utils.compileProgram

    def compile_program_no_validate(*shaders, **named):
        named.setdefault("validate", False)
        return original_compile_program(*shaders, **named)

    compile_program_no_validate._udvla_no_validate = True
    gl_shader_utils.compileProgram = compile_program_no_validate
    print("[opengl] disabled eager PyOpenGL shader validation for headless rendering", flush=True)

_disable_pyopengl_shader_validation()

import calvin_agent
from calvin_agent.evaluation.multistep_sequences import get_sequences
from calvin_agent.evaluation.utils import (
    collect_plan,
    count_success,
    create_tsne,
    get_default_model_and_env,
    get_env_state_for_initial_condition,
    get_log_dir,
    join_vis_lang,
    print_and_save,
)
from calvin_env.envs.play_table_env import get_env
from calvin_env.utils.utils import set_egl_device

from pytorch_lightning import seed_everything
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
# from robovlms.utils.config_utils import load_config
# from model_wrapper import CustomModel
from eval_utils import print_and_save, write_overall_success_rate
from model_wrapper_emu import EmuVLAModel,EmuVLAModel_i_ia,EmuVLAModel_i_aia
from model_wrapper_emu_dis import EmuVLAModel_i_ia_dis,EmuVLAModel_i_ia_dis_2stage,EmuVLAModel_i_ia_dis_2phase_decoupled
# from model_wrapper_emu_dis_kv import EmuVLAModel_i_ia_dis_kv
logger = logging.getLogger(__name__)



# Here to adjust the ACT_CHUNK and EP_LEN, our model get better performance with longer EP_LEN
ACT_CHUNK = 10
EP_LEN = 360 // ACT_CHUNK 
# NUM_SEQUENCES = 1000
NUM_SEQUENCES = 500
DEBUG_SEQ_INDICES = [11,9]  # hardcoded: only run these sequences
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

def _resolve_calvin_validation_path(dataset_path):
    dataset_path = Path(dataset_path)
    candidates = [dataset_path]
    if dataset_path.name != "validation":
        candidates.append(dataset_path / "validation")
    candidates.extend(sorted(dataset_path.glob("*/validation")))
    candidates.extend(sorted(dataset_path.glob("*/*/validation")))
    for candidate in candidates:
        if (candidate / ".hydra" / "merged_config.yaml").exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find CALVIN validation directory with .hydra/merged_config.yaml under {dataset_path}"
    )

def _resolve_calvin_conf_path(calvin_conf_path=None):
    if calvin_conf_path is not None:
        conf_dir = Path(calvin_conf_path).expanduser().resolve()
    else:
        conf_dir = Path(calvin_agent.__file__).resolve().parent.parent / "conf"

    required_files = (
        Path("callbacks/rollout/tasks/new_playtable_tasks.yaml"),
        Path("annotations/new_playtable_validation.yaml"),
    )
    missing_files = [path for path in required_files if not (conf_dir / path).is_file()]
    if missing_files:
        missing_list = ", ".join(str(conf_dir / path) for path in missing_files)
        raise FileNotFoundError(
            f"CALVIN configuration directory is incomplete: {conf_dir}. "
            f"Missing: {missing_list}. "
            "Pass --calvin_conf_path /path/to/calvin_models/conf."
        )

    return conf_dir

def make_env(dataset_path):
    val_folder = _resolve_calvin_validation_path(dataset_path)
    print(f"[calvin] using validation dataset: {val_folder}", flush=True)
    obs_space = {"rgb_obs": ["rgb_static", "rgb_gripper"], "depth_obs": []}
    # Pin this rank's PyBullet EGL renderer to its own GPU; the eglRenderer
    # plugin otherwise defaults to EGL device 0 for every DDP rank.
    set_egl_device(int(os.environ.get("LOCAL_RANK", 0)))
    return get_env(val_folder, obs_space=obs_space, show_gui=False)

def setup(backend="nccl"):
    dist.init_process_group(backend=backend)
    print(int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def evaluate_policy(
    rank,
    world_size,
    model,
    env,
    eval_sr_path,
    eval_log_dir=None,
    debug=False,
    raw_calvin=False,
    diverse_inst=False,
    calvin_conf_path=None,
    save_gifs=False,
    sequence_indices=None,
    sequence_seed=None,
):
    """Run this function to evaluate a model on the CALVIN challenge."""
    conf_dir = _resolve_calvin_conf_path(calvin_conf_path)
    print(f"[calvin] using model configuration: {conf_dir}", flush=True)

    task_cfg = OmegaConf.load(
        conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml"
    )
    task_oracle = hydra.utils.instantiate(task_cfg)
    if diverse_inst:
        with open("configs/data/calvin/lang_annotation_cache.json", "r") as f:
            val_annotations = json.load(f)
    else:
        val_annotations = OmegaConf.load(
            conf_dir / "annotations/new_playtable_validation.yaml"
        )

    eval_log_dir = get_log_dir(eval_log_dir)

    # eval_sequences = get_sequences(NUM_SEQUENCES)
    # with open("configs/data/calvin/debug_sequences_slide.json", "r") as f:
    with open("configs/data/calvin/eval_sequences.json", "r") as f:
        eval_sequences = json.load(f)
    eval_sequences = eval_sequences[:NUM_SEQUENCES]
    # if DEBUG_SEQ_INDICES:
    #     eval_sequences = [seq for i, seq in enumerate(eval_sequences) if i in DEBUG_SEQ_INDICES]
    indexed_sequences = list(enumerate(eval_sequences))
    if sequence_indices is not None:
        keep = {int(i) for i in sequence_indices}
        indexed_sequences = [p for p in indexed_sequences if p[0] in keep]
    indexed_sequences = indexed_sequences[rank::world_size]
    results = []

    if not debug:
        indexed_sequences = tqdm(indexed_sequences, position=0, leave=True)

    local_i = 0
    for sequence_i, (initial_state, eval_sequence) in indexed_sequences:
        if sequence_seed is not None:
            # Stable across rank assignments and resumed subsets.
            seed_everything(sequence_seed + sequence_i, workers=True)
        sequence_started = time.perf_counter()
        result = evaluate_sequence(
            env,
            model,
            task_oracle,
            initial_state,
            eval_sequence,
            val_annotations,
            debug,
            eval_log_dir,
            sequence_i,
            raw_calvin,
            diverse_inst=diverse_inst,
            save_gifs=save_gifs,
        )
        results.append(result)
        record = {
            "sequence_id": int(sequence_i), "result": int(result),
            "tasks": list(eval_sequence), "rank": int(rank),
            "seconds": time.perf_counter() - sequence_started,
            "sequence_seed": None if sequence_seed is None else sequence_seed + sequence_i,
        }
        with open(os.path.join(eval_log_dir, f"sequence_outcomes_rank{rank}.jsonl"), "a") as stream:
            stream.write(json.dumps(record) + "\n")
        print("[sequence_outcome] " + json.dumps(record), flush=True)
        if not debug:
            success_list = count_success(results)
            with open(eval_sr_path, "a") as f:
                line = f"{local_i}/{NUM_SEQUENCES}: "
                for sr in success_list:
                    line += f"{sr:.3f} | "
                local_i += 1
                line += "\n"
                f.write(line)
            indexed_sequences.set_description(
                " ".join(
                    [
                        f"{i + 1}/5 : {v * 100:.1f}% |"
                        for i, v in enumerate(success_list)
                    ]
                )
                + "|"
            )
        else:
            sequence_i += world_size
            local_i += 1
    return results


def evaluate_policy_ddp(
    rank,
    world_size,
    model,
    env,
    eval_sr_path,
    eval_log_dir=None,
    debug=False,
    raw_calvin=False,
    create_plan_tsne=False,
):
    """
    Run this function to evaluate a model on the CALVIN challenge.

    Args:
        model: Must implement methods of CalvinBaseModel.
        env: (Wrapped) calvin env.
        epoch:
        eval_log_dir: Path where to log evaluation results. If None, logs to /tmp/evaluation/
        debug: If True, show camera view and debug info.
        create_plan_tsne: Collect data for TSNE plots of latent plans (does not work for your custom model)

    Returns:
        Dictionary with results
    """
    epoch = 0
    conf_dir = Path("path/to/calvin/calvin_models") / "conf"
    task_cfg = OmegaConf.load(
        conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml"
    )
    task_oracle = hydra.utils.instantiate(task_cfg)
    val_annotations = OmegaConf.load(
        conf_dir / "annotations/new_playtable_validation.yaml"
    )

    eval_log_dir = get_log_dir(eval_log_dir)

    device_num = int(torch.distributed.get_world_size())
    device_id = torch.distributed.get_rank()
    interval_len = int(NUM_SEQUENCES // device_num)

    eval_sequences = get_sequences(NUM_SEQUENCES)
    eval_sequences = eval_sequences[rank::world_size]
    results = []
    plans = defaultdict(list)
    local_sequence_i = 0
    base_sequence_i = device_id * interval_len

    if not debug:
        eval_sequences = tqdm(eval_sequences, position=0, leave=True)

    for initial_state, eval_sequence in eval_sequences:
        result = evaluate_sequence(
            env,
            model,
            task_oracle,
            initial_state,
            eval_sequence,
            val_annotations,
            debug,
            eval_log_dir,
            base_sequence_i + local_sequence_i,
            raw_calvin,
        )
        results.append(result)

        success_list = count_success(results)
        with open(eval_sr_path, "a") as f:
            line = f"{local_sequence_i}/{interval_len}: "
            for sr in success_list:
                line += f"{sr:.3f} | "
            line += "\n"
            f.write(line)
        eval_sequences.set_description(
            " ".join(
                [f"{i + 1}/5 : {v * 100:.1f}% |" for i, v in enumerate(success_list)]
            )
            + "|"
        )

        local_sequence_i += 1

    def merge_multi_list(res):
        tmp = []
        for l in res:
            tmp.extend(l)
        return tmp

    def extract_iter_from_tqdm(tqdm_iter):
        return [_ for _ in tqdm_iter]

    if create_plan_tsne:
        create_tsne(plans, eval_log_dir, epoch)

    return results


def evaluate_sequence(
    env,
    model,
    task_checker,  # 任务成功判定器，检查动作是否完成任务
    initial_state,
    eval_sequence,
    val_annotations,
    debug,
    eval_log_dir,
    sequence_i,
    raw_calvin,
    diverse_inst=False,
    save_gifs=False,
):
    """Evaluates a sequence of language instructions."""
    robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)

    success_counter = 0
    if debug:
        time.sleep(1)
        print()
        print()
        print(f"Evaluating sequence: {' -> '.join(eval_sequence)}")
        print("Subtask: ", end="")
    for subtask_i, subtask in enumerate(eval_sequence):
        success = rollout(
            env,
            model,
            task_checker,
            subtask,
            val_annotations,
            debug,
            eval_log_dir,
            subtask_i,
            sequence_i,
            raw_calvin,
            diverse_inst=diverse_inst,
            save_gifs=save_gifs,
        )
        # import pdb
        # pdb.set_trace()
        if success:
            success_counter += 1
        else:
            return success_counter

    return success_counter


def rollout(
    env,
    model,
    task_oracle,
    subtask,
    val_annotations,
    debug,
    eval_log_dir,
    subtask_i,
    sequence_i,
    raw_calvin=False,
    diverse_inst=False,
    save_gifs=False,
):
    """Run the actual rollout on one subtask (which is one natural language instruction)."""
    capture_gif = debug or save_gifs
    if debug:
        print(f"{subtask} ", end="")
        time.sleep(0.5)
    if capture_gif:
        img_list = []
    obs = env.get_obs()
    # get lang annotation for subtask
    if diverse_inst:
        lang_annotation = val_annotations[sequence_i][subtask_i]
    else:
        lang_annotation = val_annotations[subtask][0]
    model.reset()  # 清空历史状态、动作历史。  每一个task都需要重新缓存！ 
    if hasattr(model, "set_episode_info"):
        model.set_episode_info(sequence_i, subtask_i, subtask)
    start_info = env.get_info()
    # from time import time
    # print("EP_LEN:",EP_LEN)
    for _ in range(EP_LEN):
        # time1 = time()
        action = model.step(obs, lang_annotation)
        # time2 = time()
        # print(f"Model step execution time: {time2 - time1:.4f} seconds")
        if action.ndim == 2:
            for single_action in action:
                # time1 = time()
                obs, _, _, current_info = env.step(single_action)
                # time2 = time()
                # print(f"Env step execution time: {time2 - time1:.4f} seconds")
                if capture_gif:
                    img_copy = copy.deepcopy(obs["rgb_obs"]["rgb_static"])
                    img_list.append(img_copy)
                # time1 = time()
                # check if current step solves a task
                current_task_info = task_oracle.get_task_info_for_set(
                    start_info, current_info, {subtask}
                )
                # time2 = time()
                # print(f"Task oracle execution time: {time2 - time1:.4f} seconds")
                if len(current_task_info) > 0:
                    if capture_gif:
                        if debug:
                            print(colored("success", "green"), end=" ")
                        clip = ImageSequenceClip(img_list, fps=30)
                        clip.write_gif(
                            os.path.join(
                                eval_log_dir, f"{sequence_i}-{subtask_i}-{subtask}-succ.gif"
                            ),
                            fps=30,
                        )
                    return True
        else:
            obs, _, _, current_info = env.step(action)
            
            if capture_gif:
                img_copy = copy.deepcopy(obs["rgb_obs"]["rgb_static"])
                img_list.append(img_copy)

            # check if current step solves a task
            current_task_info = task_oracle.get_task_info_for_set(
                start_info, current_info, {subtask}
            )
            if len(current_task_info) > 0:
                if capture_gif:
                    if debug:
                        print(colored("success", "green"), end=" ")
                    clip = ImageSequenceClip(img_list, fps=30)
                    clip.write_gif(
                        os.path.join(
                            eval_log_dir, f"{sequence_i}-{subtask_i}-{subtask}-succ.gif"
                        ),
                        fps=30,
                    )
                return True

    if capture_gif:
        if debug:
            print(colored("fail", "red"), end=" ")
        clip = ImageSequenceClip(img_list, fps=30)
        clip.write_gif(
            os.path.join(eval_log_dir, f"{sequence_i}-{subtask_i}-{subtask}-fail.gif"),
            fps=30,
        )
    return False


def parser_args():
    seed_everything(0, workers=True)  # type:ignore
    parser = argparse.ArgumentParser(
        description="Evaluate a trained model on multistep sequences with language goals."
    )
    # default dataset path
    parser.add_argument(
        "--dataset_path",
        default="/data/user/wsong890/user68/data/task_ABCD_D",
        type=str,
        help="Path to the dataset root directory.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print debug info and visualize environment.",
    )
    parser.add_argument(
        "--save_gifs",
        action="store_true",
        help="Save rollout GIFs to the evaluation result directory without enabling debug mode.",
    )
    parser.add_argument(
        "--save_future_images",
        action="store_true",
        help=(
            "Decode and save the selected future-image prediction from every "
            "planning call. Images are written below "
            "<eval_log_dir>/future_images/rank_<rank>/, grouped by sequence "
            "and subtask. Currently supported by --dis_i2a_2phase_decoupled."
        ),
    )
    parser.add_argument(
        "--log_particle_stats",
        action="store_true",
        help=(
            "Write per-chunk per-particle diagnostics (selection score, "
            "FAST-decoded motion magnitude, gripper pattern, EOA presence) "
            "to particle_stats_rank{r}.jsonl in the eval log dir. "
            "Observation-only; sampling behavior is unchanged."
        ),
    )
    parser.add_argument(
        "--debug_image",
        action="store_true",
        help="Alias for --save_gifs.",
    )

    parser.add_argument("--emu_hub", type=str, default="")
    parser.add_argument("--vq_hub", type=str, default="/data/user/wsong890/user68/project/UniVLA/pretrain/model/model/Emu3-Stage1")
    parser.add_argument("--vision_hub", type=str, default="/data/user/wsong890/user68/project/UniVLA/pretrain/model/model/Emu3-VisionTokenizer")
    parser.add_argument("--device_id", default=0, type=int, help="CUDA device")
    parser.add_argument("--no_cache", action="store_true")
    parser.add_argument("--no_nccl", action="store_true")
    parser.add_argument("--raw_calvin", action="store_true")
    parser.add_argument("--debug_model", action="store_true")
    parser.add_argument("--diverse_inst", action="store_true")
    parser.add_argument("--CACHE_ROOT", type=str, default='./logs/calvin_exp_main/univla_calvin_abcd_video')
    parser.add_argument("--eval_output_dir", type=str, default=None,
                        help="Exact output directory shared by all ranks; default creates a dated directory.")
    parser.add_argument("--sequence_seed", type=int, default=None,
                        help="Optional seed base plus original sequence ID, independent of rank assignment.")
    parser.add_argument("--log_action_validity", action="store_true",
                        help="Record FAST coefficient counts and invalid Unicode without changing actions.")
    parser.add_argument("--calvin_conf_path", type=str, default=None)
    parser.add_argument("--action_tokenizer", type=str, default="/root/autodl-tmp/projects/UD-VLA/pretrain/fast_calvin_abcd_a10_s50")
    parser.add_argument("--num_sequences", default=500, type=int, help="number of CALVIN sequences to evaluate")
    parser.add_argument("--evla_i2ia", action="store_true")
    parser.add_argument("--evla_i2aia", action="store_true")
    parser.add_argument("--use_jacobi_generate", action="store_true")
    parser.add_argument("--action_chunk", default=10, type=int, help="action chunk")
    parser.add_argument("--window_size", default=1, type=int, help="window size")
    parser.add_argument("--use_mutil_maxnewtokens", action="store_true")
    parser.add_argument("--max_new_tokens", default=747+70, type=int, help="max new tokens")
    parser.add_argument("--dis_i2a", action="store_true")
    parser.add_argument("--dis_i2a_2stage", action="store_true")
    parser.add_argument("--dis_i2a_2phase_decoupled", action="store_true")
    parser.add_argument("--image_steps_phase1", default=32, type=int, help="Phase 1 steps (image denoising only)")
    parser.add_argument("--image_horizon", default=None, type=int,
                        help="Complete image masking at this joint denoising call; default uses --steps.")
    parser.add_argument("--action_noise_schedule", default="cosine", type=str,
            help="Mask schedule for the phase-2 action region: cosine|linear|pow{K}|sigmoid|custom. "
                 "custom reveals ceil(70/T) tokens/step early then one fewer late, sized to the "
                 "phase-2 step count T = steps - image_steps_phase1 (2/step x30 then 1/step x10 at T=40). "
                 "pow with K<1 (e.g. pow0.5, pow0.75) front-loads reveals to match FAST's low->high frequency token order.")
    parser.add_argument(
        "--defer_eoa_until_phase2_step",
        default=0,
        type=int,
        help=(
            "Prioritize sampled EOA candidates inside the existing action "
            "mask quota while phase2_step < N, then allow normal EOA "
            "commitment starting at step N. This does not add schedule debt. "
            "0 disables deferral; use a short gate such as 5-8 (recommended: "
            "8) and keep N away from SMC resampling boundaries."
        ),
    )
    parser.add_argument(
        "--remdm_strategy",
        default="none",
        choices=["none", "loop"],
        help=(
            "Remasking sampler for phase-2 action tokens. 'loop' keeps the "
            "confidence-ordered MaskGIT reveal and additionally remasks the k "
            "lowest-confidence committed tokens per step (ReMDM App. D.4 "
            "MaskGIT-style loop); 'none' preserves the original sampler."
        ),
    )
    parser.add_argument(
        "--remdm_loop_k",
        default=2,
        type=int,
        help="Committed action tokens remasked per loop step (>= 1).",
    )
    parser.add_argument(
        "--remdm_loop_tail_freeze",
        default=3,
        type=int,
        help=(
            "Final phase-2 steps that never remask, so every re-decode still "
            "has reveal steps behind it (>= 1)."
        ),
    )
    parser.add_argument(
        "--remdm_loop_start_step",
        default=0,
        type=int,
        help=(
            "First phase-2 step at which loop remasking may occur, so the "
            "reveal schedule commits an undisturbed backbone first. The loop "
            "window is [start_step, phase2_steps - tail_freeze); 0 preserves "
            "the previous behavior."
        ),
    )
    parser.add_argument(
        "--remdm_loop_criterion",
        default="lowconf",
        choices=["lowconf", "drop", "challenger"],
        help=(
            "Loop remask ranking. 'lowconf' remasks the k lowest-confidence "
            "committed tokens every step (always spends the budget). 'drop' "
            "remasks up to k committed tokens whose confidence fell more "
            "than --remdm_drop_delta nats below their commit-time value: "
            "repairs regretted early commits, protects freshly committed "
            "low-confidence (plan) tokens, and remasks nothing when nothing "
            "is regretted. 'challenger' remasks up to k committed tokens that "
            "the current best alternative beats by more than "
            "--remdm_challenger_margin nats (age-gated by --remdm_min_age). "
            "EOA is never remasked (its drop is universal and carries no signal)."
        ),
    )
    parser.add_argument(
        "--remdm_drop_delta",
        default=1.5,
        type=float,
        help=(
            "Regret threshold in nats for --remdm_loop_criterion drop "
            "(probe-calibrated: ~3-5 tokens/step exceed 1.5 in the "
            "post-plan wave)."
        ),
    )
    parser.add_argument(
        "--remdm_challenger_margin",
        default=1.0,
        type=float,
        help=(
            "Margin in nats by which the current argmax must beat the held "
            "token for --remdm_loop_criterion challenger (held == argmax gives 0)."
        ),
    )
    parser.add_argument(
        "--remdm_aux_lowconf_k",
        default=0,
        type=int,
        help=(
            "Extra loop budget: additionally remask up to this many lowest-"
            "confidence committed tokens whose last commit is at least "
            "--remdm_min_age steps old (on top of the primary criterion; "
            "positions already selected are excluded). 0 disables."
        ),
    )
    parser.add_argument(
        "--remdm_min_age",
        default=3,
        type=int,
        help=(
            "Age gate (phase-2 steps since a position's last commit) for the "
            "challenger criterion and --remdm_aux_lowconf_k; keeps freshly "
            "(re-)committed tokens from being remasked before they gather "
            "context. 0 disables the gate."
        ),
    )
    parser.add_argument(
        "--action_reveal_order",
        default="confidence",
        choices=["confidence", "coarse_to_fine"],
        help=(
            "Phase-2 action reveal ranking. 'confidence' is the MaskGIT order. "
            "'coarse_to_fine' adds a per-band bonus to the reveal confidence "
            "so low-frequency FAST tokens (the plan) commit before the "
            "details: bands split at --action_bands, band j gets "
            "--action_band_bonus * (n_bands-1-j) nats."
        ),
    )
    parser.add_argument(
        "--action_band_bonus",
        default=25.0,
        type=float,
        help=(
            "Per-band bonus in nats for --action_reveal_order coarse_to_fine; "
            ">~20 makes the order band-sequential, small values a soft preference."
        ),
    )
    parser.add_argument(
        "--action_bands",
        default="14,35",
        type=str,
        help=(
            "Comma-separated band boundaries over the 69 action slots for "
            "--action_reveal_order coarse_to_fine (default 14,35 = the probes' "
            "coarse/mid/fine bands)."
        ),
    )
    parser.add_argument(
        "--remdm_temperature",
        default=1.0,
        type=float,
        help="Positive logits temperature for phase-2 action candidates.",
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
            "are final. 'linear' ramps evenly across all phase-2 steps."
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
            "action-independent. Uses the full-prefix KV cache (verified "
            "equal to no-cache) and cuts the phase-2 batched work from "
            "817xN rows to 747 + 70xN. Requires the prefix KV cache."
        ),
    )
    parser.add_argument(
        "--offload_vision_tokenizer",
        action="store_true",
        help=(
            "Park the vision tokenizer on CPU between the per-step image "
            "encode and the next env step (auto-enabled when "
            "--smc_particles > 1). Saves ~0.6 GB during denoising at the "
            "cost of one CPU<->GPU transfer per env step."
        ),
    )
    parser.add_argument(
        "--smc_select_mode",
        default="argmax",
        choices=["argmax", "sample"],
        help=(
            "Final particle readout. 'argmax' executes the max-score particle "
            "(mode-seeking; repeated visits to the same state retry the same "
            "chunk). 'sample' draws from a truncated softmax over particle "
            "scores (the statistically correct SMC readout), so retries "
            "execute decorrelated feasible attempts."
        ),
    )
    parser.add_argument(
        "--smc_select_temperature",
        default=0.1,
        type=float,
        help=(
            "Softmax temperature over mean per-token log-confidence scores "
            "for --smc_select_mode sample; ->0 recovers argmax."
        ),
    )
    parser.add_argument(
        "--smc_select_floor",
        default=0.15,
        type=float,
        help=(
            "Feasibility floor for sampled selection: only particles within "
            "this many nats/token of the leader can be drawn."
        ),
    )
    parser.add_argument(
        "--smc_rejuvenate",
        default="off",
        choices=["off", "lowconf", "coarse"],
        help=(
            "Resample-move rejuvenation: after ancestor resampling, remask "
            "committed action tokens on duplicate clones (one pristine copy "
            "per unique ancestor is kept) so duplicates re-decode "
            "independently instead of staying exact copies. 'lowconf' "
            "remasks the lowest-confidence committed tokens, 'coarse' the "
            "earliest (FAST low-frequency) ones, re-sampling the coarse "
            "trajectory."
        ),
    )
    parser.add_argument(
        "--smc_rejuvenate_tokens",
        default=12,
        type=int,
        help="Committed action tokens remasked per duplicate clone (>= 1).",
    )
    parser.add_argument(
        "--smc_rejuvenate_commit_cap",
        default=4,
        type=int,
        help=(
            "Per-step commit cap for rejuvenated rows so the remasked "
            "backlog amortizes over the remaining steps instead of "
            "bulk-committing (schedule-debt guard)."
        ),
    )
    parser.add_argument(
        "--sequence_indices",
        default=None,
        type=str,
        help=(
            "Evaluate only these original sequence indices: a comma-separated "
            "list or a path to a JSON list (e.g. the hard set). GIF names, "
            "logs and results keep the original indices."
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
    parser.add_argument(
        "--dllm_refresh_interval",
        default=4,
        type=int,
        help="Run a full refresh every N local iterations in each cached phase.",
    )
    parser.add_argument(
        "--dllm_transfer_ratio",
        default=0.25,
        type=float,
        help="Fraction of image rows refreshed by V-verify on cached iterations.",
    )
    parser.add_argument("--dis_i2a_kv", action="store_true")
    parser.add_argument("--disable_kv_cache", action="store_true")
    parser.add_argument("--action_steps", default=28, type=int, help="action steps")
    parser.add_argument("--image_steps", default=64, type=int, help="image steps")
    parser.add_argument("--steps", default=64, type=int, help="image steps")

    args = parser.parse_args()
    if args.image_horizon is not None:
        if not args.dis_i2a_2phase_decoupled:
            parser.error("--image_horizon requires --dis_i2a_2phase_decoupled")
        if not 1 <= args.image_horizon <= args.steps:
            parser.error("--image_horizon must be between 1 and --steps")
    if args.sequence_seed is not None and not 0 <= args.sequence_seed < 2**32 - args.num_sequences:
        parser.error("--sequence_seed must keep every sequence seed within uint32")
    dllm_phase1_requested = args.use_dllm_cache_phase1
    dllm_phase2_requested = (
        args.use_dllm_cache_phase2
        or args.use_dllm_cache
    )
    dllm_requested = dllm_phase1_requested or dllm_phase2_requested
    if args.dllm_refresh_interval < 1:
        parser.error("--dllm_refresh_interval must be at least 1")
    if not 0.0 <= args.dllm_transfer_ratio <= 1.0:
        parser.error("--dllm_transfer_ratio must be in [0, 1]")
    if dllm_requested and not args.dis_i2a_2phase_decoupled:
        parser.error(
            "dLLM cache flags require --dis_i2a_2phase_decoupled"
        )
    remdm_requested = args.remdm_strategy != "none"
    if args.defer_eoa_until_phase2_step < 0:
        parser.error("--defer_eoa_until_phase2_step must be >= 0")
    if args.defer_eoa_until_phase2_step > 0:
        if not args.dis_i2a_2phase_decoupled:
            parser.error(
                "--defer_eoa_until_phase2_step requires "
                "--dis_i2a_2phase_decoupled"
            )
        phase2_steps = args.steps - args.image_steps_phase1
        if not 0 < args.defer_eoa_until_phase2_step < phase2_steps:
            parser.error(
                "--defer_eoa_until_phase2_step must be smaller than the "
                "positive phase-2 step count (--steps - --image_steps_phase1)"
            )
    if remdm_requested and not args.dis_i2a_2phase_decoupled:
        parser.error("--remdm_strategy requires --dis_i2a_2phase_decoupled")
    if args.action_argmax and not args.dis_i2a_2phase_decoupled:
        parser.error("--action_argmax requires --dis_i2a_2phase_decoupled")
    if args.save_future_images and not args.dis_i2a_2phase_decoupled:
        parser.error(
            "--save_future_images currently requires "
            "--dis_i2a_2phase_decoupled"
        )
    if remdm_requested and dllm_requested:
        parser.error(
            "--remdm_strategy does not support the dLLM feature cache yet"
        )
    if remdm_requested and not 0 <= args.image_steps_phase1 < args.steps:
        parser.error(
            "--remdm_strategy requires 0 <= --image_steps_phase1 < --steps"
        )
    if args.remdm_loop_k < 1:
        parser.error("--remdm_loop_k must be >= 1")
    if args.remdm_loop_tail_freeze < 1:
        parser.error("--remdm_loop_tail_freeze must be >= 1")
    if args.remdm_loop_start_step < 0:
        parser.error("--remdm_loop_start_step must be >= 0")
    if args.remdm_loop_criterion == "drop" and not remdm_requested:
        parser.error("--remdm_loop_criterion drop requires --remdm_strategy loop")
    if args.remdm_loop_criterion == "challenger" and not remdm_requested:
        parser.error("--remdm_loop_criterion challenger requires --remdm_strategy loop")
    if not math.isfinite(args.remdm_drop_delta) or args.remdm_drop_delta < 0:
        parser.error("--remdm_drop_delta must be finite and >= 0")
    if not math.isfinite(args.remdm_challenger_margin) or args.remdm_challenger_margin < 0:
        parser.error("--remdm_challenger_margin must be finite and >= 0")
    if args.remdm_aux_lowconf_k < 0:
        parser.error("--remdm_aux_lowconf_k must be >= 0")
    if args.remdm_aux_lowconf_k > 0 and not remdm_requested:
        parser.error("--remdm_aux_lowconf_k requires --remdm_strategy loop")
    if args.remdm_min_age < 0:
        parser.error("--remdm_min_age must be >= 0")
    try:
        action_bands = [int(b) for b in args.action_bands.split(",") if b.strip()]
    except ValueError:
        parser.error("--action_bands must be comma-separated integers")
    if args.action_reveal_order != "confidence":
        if not args.dis_i2a_2phase_decoupled:
            parser.error("--action_reveal_order requires --dis_i2a_2phase_decoupled")
        if dllm_requested:
            parser.error(
                "--action_reveal_order coarse_to_fine does not support the dLLM "
                "feature cache (cached steps would skip the band bias)"
            )
        if not math.isfinite(args.action_band_bonus) or args.action_band_bonus < 0:
            parser.error("--action_band_bonus must be finite and >= 0")
        if (
            not action_bands
            or action_bands != sorted(set(action_bands))
            or not all(0 < b < 69 for b in action_bands)
        ):
            parser.error("--action_bands must be strictly increasing integers in (0, 69)")
    if not math.isfinite(args.remdm_temperature) or args.remdm_temperature <= 0.0:
        parser.error("--remdm_temperature must be finite and positive")
    if args.remdm_temperature_end is not None:
        if (
            not math.isfinite(args.remdm_temperature_end)
            or args.remdm_temperature_end <= 0.0
        ):
            parser.error("--remdm_temperature_end must be finite and positive")
        if not remdm_requested:
            parser.error("--remdm_temperature_end requires --remdm_strategy loop")
    if args.smc_particles < 1:
        parser.error("--smc_particles must be >= 1")
    smc_requested = args.smc_particles > 1
    if smc_requested and not args.dis_i2a_2phase_decoupled:
        parser.error("--smc_particles > 1 requires --dis_i2a_2phase_decoupled")
    if smc_requested and dllm_requested:
        parser.error(
            "--smc_particles > 1 does not support the dLLM feature cache yet"
        )
    if smc_requested and not 0 <= args.image_steps_phase1 < args.steps:
        parser.error(
            "--smc_particles > 1 requires 0 <= --image_steps_phase1 < --steps"
        )
    if not 0.0 < args.smc_resample_threshold <= 1.0:
        parser.error("--smc_resample_threshold must be in (0, 1]")
    if args.smc_resample_interval < 1:
        parser.error("--smc_resample_interval must be >= 1")
    if args.defer_eoa_until_phase2_step > 8:
        logging.warning(
            "A short EOA gate (5-8 phase-2 steps) is recommended; got N=%d.",
            args.defer_eoa_until_phase2_step,
        )
    if (
        smc_requested
        and args.defer_eoa_until_phase2_step > 0
        and args.defer_eoa_until_phase2_step % args.smc_resample_interval == 0
    ):
        logging.warning(
            "EOA gate N=%d unlocks immediately after an SMC resampling "
            "boundary; choose a smaller gate away from multiples of %d.",
            args.defer_eoa_until_phase2_step,
            args.smc_resample_interval,
        )
    if not 0.0 <= args.smc_blend_alpha <= 1.0:
        parser.error("--smc_blend_alpha must be in [0, 1]")
    if args.smc_shared_image and args.smc_particles <= 1:
        parser.error("--smc_shared_image requires --smc_particles > 1")
    if args.smc_shared_image and args.disable_kv_cache:
        parser.error("--smc_shared_image requires the prefix KV cache")
    if (
        not math.isfinite(args.smc_action_temperature)
        or args.smc_action_temperature <= 0.0
    ):
        parser.error("--smc_action_temperature must be finite and positive")
    if args.smc_select_mode == "sample" and not smc_requested:
        parser.error("--smc_select_mode sample requires --smc_particles > 1")
    if (
        not math.isfinite(args.smc_select_temperature)
        or args.smc_select_temperature <= 0.0
    ):
        parser.error("--smc_select_temperature must be finite and positive")
    if not math.isfinite(args.smc_select_floor) or args.smc_select_floor < 0.0:
        parser.error("--smc_select_floor must be finite and >= 0")
    if args.smc_rejuvenate != "off" and not smc_requested:
        parser.error("--smc_rejuvenate requires --smc_particles > 1")
    if args.smc_rejuvenate_tokens < 1:
        parser.error("--smc_rejuvenate_tokens must be >= 1")
    if args.smc_rejuvenate_commit_cap < 1:
        parser.error("--smc_rejuvenate_commit_cap must be >= 1")
    if (
        args.dis_i2a_2phase_decoupled
        and args.action_noise_schedule == "custom"
        and args.steps <= args.image_steps_phase1
    ):
        parser.error(
            "--action_noise_schedule custom requires --steps > --image_steps_phase1"
        )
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
    setup(backend="gloo" if args.no_nccl else "nccl")
    CACHE_ROOT = args.CACHE_ROOT
    from datetime import datetime
    eval_log_dir = args.eval_output_dir or os.path.join(CACHE_ROOT, f'eval_{datetime.now().strftime("%Y%m%d_%H%M")}')
    os.makedirs(eval_log_dir, exist_ok=True)
    future_image_root = os.path.join(eval_log_dir, "future_images")

    args.local_rank, args.rank, args.world_size = world_info_from_env()
    global ACT_CHUNK,EP_LEN,NUM_SEQUENCES
    ACT_CHUNK = args.action_chunk
    EP_LEN = 360 // ACT_CHUNK
    NUM_SEQUENCES = args.num_sequences
    env = make_env(args.dataset_path)

    if args.evla_i2ia:
        model = EmuVLAModel_i_ia(  # 先生成图像(747 tokens)，再生成动作(70 tokens)
            emu_hub=args.emu_hub,
            vq_hub=args.vq_hub,
            vision_hub=args.vision_hub,
            device=torch.device("cuda"),
            raw_calvin=args.raw_calvin,
            use_jacobi_generate=args.use_jacobi_generate,
            window_size=args.window_size,
            use_mutil_maxnewtokens=args.use_mutil_maxnewtokens,
            max_new_tokens=args.max_new_tokens,
            action_chunk=args.action_chunk
        )
    elif args.evla_i2aia:
        model = EmuVLAModel_i_aia(  # i-aia 模式，可生成多个动作序列
            emu_hub=args.emu_hub,
            vq_hub=args.vq_hub,
            vision_hub=args.vision_hub,
            device=torch.device("cuda"),
            raw_calvin=args.raw_calvin,
            use_jacobi_generate=args.use_jacobi_generate,
            
        )
    elif args.dis_i2a:
        model = EmuVLAModel_i_ia_dis(
            emu_hub=args.emu_hub,
            vq_hub=args.vq_hub,
            vision_hub=args.vision_hub,
            device=torch.device("cuda"),
            raw_calvin=args.raw_calvin,
            use_jacobi_generate=args.use_jacobi_generate,
            steps=args.steps,
            use_kv_cache=not args.disable_kv_cache,
            action_tokenizer=args.action_tokenizer,
        )
    elif args.dis_i2a_2stage:
        model = EmuVLAModel_i_ia_dis_2stage(  # 先去噪图像(64步)，再去噪动作(28步)
            emu_hub=args.emu_hub,
            vq_hub=args.vq_hub,
            vision_hub=args.vision_hub,
            device=torch.device("cuda"),
            raw_calvin=args.raw_calvin,
            use_jacobi_generate=args.use_jacobi_generate,
            action_steps=args.action_steps,
            image_steps=args.image_steps,
            steps=args.steps,
            use_kv_cache=not args.disable_kv_cache,
            action_tokenizer=args.action_tokenizer,
        )
    elif args.dis_i2a_2phase_decoupled:
        model = EmuVLAModel_i_ia_dis_2phase_decoupled(  # 先去噪图像(image_steps_phase1步)，再同时去噪图像和动作
            emu_hub=args.emu_hub,
            vq_hub=args.vq_hub,
            vision_hub=args.vision_hub,
            device=torch.device("cuda"),
            raw_calvin=args.raw_calvin,
            use_jacobi_generate=args.use_jacobi_generate,
            steps=args.steps,
            image_steps_phase1=args.image_steps_phase1,
            image_horizon=args.image_horizon,
            action_noise_schedule=args.action_noise_schedule,
            defer_eoa_until_phase2_step=args.defer_eoa_until_phase2_step,
            remdm_strategy=args.remdm_strategy,
            remdm_temperature=args.remdm_temperature,
            remdm_temperature_end=args.remdm_temperature_end,
            remdm_temperature_anneal=args.remdm_temperature_anneal,
            remdm_loop_k=args.remdm_loop_k,
            remdm_loop_tail_freeze=args.remdm_loop_tail_freeze,
            remdm_loop_start_step=args.remdm_loop_start_step,
            remdm_loop_criterion=args.remdm_loop_criterion,
            remdm_drop_delta=args.remdm_drop_delta,
            remdm_challenger_margin=args.remdm_challenger_margin,
            remdm_aux_lowconf_k=args.remdm_aux_lowconf_k,
            remdm_min_age=args.remdm_min_age,
            action_reveal_order=args.action_reveal_order,
            action_band_bonus=args.action_band_bonus,
            action_bands=args.action_bands,
            action_argmax=args.action_argmax,
            smc_particles=args.smc_particles,
            smc_resample_threshold=args.smc_resample_threshold,
            smc_action_temperature=args.smc_action_temperature,
            smc_resample_interval=args.smc_resample_interval,
            smc_weight_mode=args.smc_weight_mode,
            smc_blend_alpha=args.smc_blend_alpha,
            smc_hole_debit=args.smc_hole_debit,
            smc_shared_image=args.smc_shared_image,
            smc_select_mode=args.smc_select_mode,
            smc_select_temperature=args.smc_select_temperature,
            smc_select_floor=args.smc_select_floor,
            smc_rejuvenate=args.smc_rejuvenate,
            smc_rejuvenate_tokens=args.smc_rejuvenate_tokens,
            smc_rejuvenate_commit_cap=args.smc_rejuvenate_commit_cap,
            offload_vision_tokenizer=args.offload_vision_tokenizer,
            save_future_images=args.save_future_images,
            future_image_dir=(
                os.path.join(future_image_root, f"rank_{args.rank}")
                if args.save_future_images
                else None
            ),
            particle_stats_path=(
                os.path.join(
                    eval_log_dir, f"particle_stats_rank{args.rank}.jsonl"
                )
                if args.log_particle_stats
                else None
            ),
            use_kv_cache=not args.disable_kv_cache,
            action_tokenizer=args.action_tokenizer,
            use_dllm_cache=args.use_dllm_cache,
            use_dllm_cache_phase1=args.use_dllm_cache_phase1,
            use_dllm_cache_phase2=args.use_dllm_cache_phase2,
            dllm_refresh_interval=args.dllm_refresh_interval,
            dllm_transfer_ratio=args.dllm_transfer_ratio,
        )
    else: #iai2a  
        model = EmuVLAModel(
            emu_hub=args.emu_hub,
            vq_hub=args.vq_hub,
            vision_hub=args.vision_hub,
            device=torch.device("cuda"),
            raw_calvin=args.raw_calvin,
            use_jacobi_generate=args.use_jacobi_generate
        )

    if args.log_action_validity:
        from action_validity import install_action_validity_logger
        install_action_validity_logger(
            model, Path(eval_log_dir) / f"action_validity_rank{args.rank}.jsonl"
        )
    with open(Path(eval_log_dir) / f"run_args_rank{args.rank}.json", "w") as stream:
        json.dump(vars(args), stream, indent=2)
    sr_path = os.path.join(eval_log_dir, f"success_rate_calvin.txt")
    result_path = os.path.join(
        eval_log_dir, f"results_calvin_rand-{args.rank}.json"
    )
    cache_file = os.path.join(eval_log_dir, f"meta_info.json")

    if not args.no_cache and args.local_rank == 0:
        if os.path.exists(cache_file):
            os.system(f"sudo rm {cache_file}")
        with open(cache_file, "w") as f:
            _info = {
                "eval_sr_path": sr_path,
                "eval_result_path": result_path,
                "eval_log_dir": eval_log_dir,
                "future_image_dir": (
                    future_image_root if args.save_future_images else None
                ),
            }
            json.dump(_info, f, indent=2)

    sequence_indices = None
    if args.sequence_indices:
        if args.sequence_indices.endswith(".json"):
            with open(args.sequence_indices) as f:
                sequence_indices = [int(i) for i in json.load(f)]
        else:
            sequence_indices = [
                int(tok)
                for tok in args.sequence_indices.split(",")
                if tok.strip()
            ]

    results = evaluate_policy(
        args.rank,
        args.world_size,
        model,
        env,
        eval_sr_path=sr_path,
        eval_log_dir=eval_log_dir,
        debug=args.debug,
        diverse_inst=args.diverse_inst,
        calvin_conf_path=args.calvin_conf_path,
        save_gifs=args.save_gifs or args.debug_image,
        sequence_indices=sequence_indices,
        sequence_seed=args.sequence_seed,
    )

    # gather results
    with open("configs/data/calvin/eval_sequences.json", "r") as f:
        eval_sequences = json.load(f)
    eval_sequences = eval_sequences[:NUM_SEQUENCES]
    indexed_sequences = list(enumerate(eval_sequences))
    if sequence_indices is not None:
        keep = {int(i) for i in sequence_indices}
        indexed_sequences = [p for p in indexed_sequences if p[0] in keep]
    rank_indexed_sequences = indexed_sequences[args.rank :: args.world_size]
    eval_sequences = [seq for _, seq in rank_indexed_sequences]
    print_and_save(
        results,
        eval_sequences,
        result_path,
        None,
        sequence_ids=[idx for idx, _ in rank_indexed_sequences],
    )
    # Ranks finish tens of minutes apart (beyond the gloo collective timeout),
    # so the last rank to save produces the combined summary from the JSONs.
    if write_overall_success_rate(
        eval_log_dir, args.world_size, expected_num_sequences=len(indexed_sequences)
    ):
        print(
            "[calvin] wrote overall summary:",
            os.path.join(eval_log_dir, "success_rate_overall.txt"),
        )
    
    if len(model.inference_time) > 0:
        speed_mean = float(np.mean(model.inference_time))
        speed_min = float(np.min(model.inference_time))
        speed_max = float(np.max(model.inference_time))
    else:
        speed_mean = speed_min = speed_max = None
    print("speed_mean:", speed_mean)
    print("speed_min:", speed_min)
    print("speed_max:", speed_max)
    speed_info = {"speed_mean": speed_mean, "speed_min": speed_min, "speed_max": speed_max}
    if hasattr(model, "kv_cache_hits"):
        speed_info.update({
            "kv_cache_hits": int(model.kv_cache_hits),
            "kv_cache_misses": int(model.kv_cache_misses),
            "kv_cache_prefix_tokens": int(model.kv_cache_prefix_tokens),
            "kv_cache_suffix_tokens": int(model.kv_cache_suffix_tokens),
            "action_kv_cache_hits": int(getattr(model, "action_kv_cache_hits", 0)),
            "action_kv_cache_misses": int(getattr(model, "action_kv_cache_misses", 0)),
            "action_kv_cache_prefix_tokens": int(getattr(model, "action_kv_cache_prefix_tokens", 0)),
            "action_kv_cache_suffix_tokens": int(getattr(model, "action_kv_cache_suffix_tokens", 0)),
        })
        print("KV cache hits/misses:", model.kv_cache_hits, model.kv_cache_misses)
    if hasattr(model, "use_dllm_cache"):
        speed_info.update({
            "use_dllm_cache": bool(model.use_dllm_cache),
            "use_dllm_cache_phase1": bool(model.use_dllm_cache_phase1),
            "use_dllm_cache_phase2": bool(model.use_dllm_cache_phase2),
            "dllm_refresh_interval": int(model.dllm_refresh_interval),
            "dllm_transfer_ratio": float(model.dllm_transfer_ratio),
            "dllm_cache_refreshes": int(model.dllm_cache_refreshes),
            "dllm_cache_skips": int(model.dllm_cache_skips),
            "dllm_cache_phase1_refreshes": int(
                model.dllm_cache_phase1_refreshes
            ),
            "dllm_cache_phase1_skips": int(model.dllm_cache_phase1_skips),
            "dllm_cache_phase2_refreshes": int(
                model.dllm_cache_phase2_refreshes
            ),
            "dllm_cache_phase2_skips": int(model.dllm_cache_phase2_skips),
        })
        print(
            "dLLM cache refreshes/skips:",
            model.dllm_cache_refreshes,
            model.dllm_cache_skips,
        )
        print(
            "dLLM phase-1 refreshes/skips:",
            model.dllm_cache_phase1_refreshes,
            model.dllm_cache_phase1_skips,
        )
        print(
            "dLLM phase-2 refreshes/skips:",
            model.dllm_cache_phase2_refreshes,
            model.dllm_cache_phase2_skips,
        )
    if hasattr(model, "remdm_strategy"):
        speed_info.update({
            "steps": int(model.steps),
            "image_steps_phase1": int(model.image_steps_phase1),
            "image_horizon": int(model.image_horizon),
            "action_noise_schedule": str(model.action_noise_schedule),
            "defer_eoa_until_phase2_step": int(
                model.defer_eoa_until_phase2_step
            ),
            "eoa_deferral_mode": str(model.eoa_deferral_mode),
            "eoa_commitments_deferred": int(model.eoa_commitments_deferred),
            "eoa_defer_quota_overflows": int(
                model.eoa_defer_quota_overflows
            ),
            "remdm_strategy": str(model.remdm_strategy),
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
            "remdm_loop_criterion": str(model.remdm_loop_criterion),
            "remdm_drop_delta": float(model.remdm_drop_delta),
            "remdm_challenger_margin": float(model.remdm_challenger_margin),
            "remdm_aux_lowconf_k": int(model.remdm_aux_lowconf_k),
            "remdm_min_age": int(model.remdm_min_age),
            "action_reveal_order": str(model.action_reveal_order),
            "action_band_bonus": float(model.action_band_bonus),
            "action_bands": list(model.action_bands),
            "action_argmax": bool(model.action_argmax),
            "remdm_remasks": int(model.remdm_remasks),
            "remdm_unmasks": int(model.remdm_unmasks),
            "save_future_images": bool(
                getattr(model, "save_future_images", False)
            ),
            "future_images_saved": int(
                getattr(model, "future_images_saved", 0)
            ),
            "future_image_save_failures": int(
                getattr(model, "future_image_save_failures", 0)
            ),
        })
        print(
            "ReMDM remasks/unmasks:",
            model.remdm_remasks,
            model.remdm_unmasks,
        )
        print(
            "EOA commitments deferred/quota overflows:",
            model.eoa_commitments_deferred,
            model.eoa_defer_quota_overflows,
        )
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
            "smc_select_mode": str(model.smc_select_mode),
            "smc_select_temperature": float(model.smc_select_temperature),
            "smc_select_floor": float(model.smc_select_floor),
            "smc_rejuvenate": str(model.smc_rejuvenate),
            "smc_rejuvenate_tokens": int(model.smc_rejuvenate_tokens),
            "smc_rejuvenate_commit_cap": int(model.smc_rejuvenate_commit_cap),
            "smc_rejuvenation_events": int(model.smc_rejuvenation_events),
            "smc_rejuvenated_tokens": int(model.smc_rejuvenated_tokens),
            "smc_resamples": int(model.smc_resamples),
            "smc_phase2_steps": int(model.smc_phase2_steps),
        })
        print(
            "SMC resamples/phase-2 steps:",
            model.smc_resamples,
            model.smc_phase2_steps,
        )
    json.dump(speed_info, open(os.path.join(eval_log_dir, f"speed_info_rank{args.rank}.json"), "w"))


    if args.no_cache and args.local_rank == 0:
        os.system("sudo rm -r ./temp/")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
