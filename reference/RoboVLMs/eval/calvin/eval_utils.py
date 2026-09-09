from collections import Counter
import json
import math
import copy
import numpy as np
from pathlib import Path
import os

from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger


def init_trainer_config(configs):
    # TODO: currently for other strategy we directly use the default settings.
    trainer_config = copy.deepcopy(configs["trainer"])
    trainer_config["devices"] = configs.get("gpus", "auto")
    trainer_config["num_nodes"] = configs.get("num_nodes", 1)
    trainer_config["gradient_clip_val"] = configs.get("gradient_clip_val", 0.0)
    exp_name = configs.get("exp_name", "default")

    if "strategy" not in trainer_config or trainer_config["strategy"] == "ddp":
        trainer_config["strategy"] = DDPStrategy(find_unused_parameters=True)

    # init loggers
    loggers = None
    log_dir = Path(os.path.join(get_date_str(), exp_name))
    configs["log_dir"] = configs["log_root"] / log_dir
    if isinstance(trainer_config.get("logger"), list):
        loggers = []
        for logger in trainer_config.get("logger"):
            if logger == "tensorboard":
                loggers.append(
                    TensorBoardLogger(configs["log_dir"].as_posix(), name=exp_name)
                )
            elif logger == "csv":
                loggers.append(CSVLogger(configs["log_dir"].as_posix(), name=exp_name))
            else:
                raise NotImplementedError

    trainer_config["logger"] = loggers

    ckpt_dir = Path(os.path.join(get_date_str(), exp_name))
    configs["output_dir"] = configs["output_root"] / ckpt_dir

    configs["log_dir"].mkdir(parents=True, exist_ok=True)
    configs["output_dir"].mkdir(parents=True, exist_ok=True)
    configs["cache_root"].mkdir(parents=True, exist_ok=True)
    # os.system(f"sudo chmod 777 -R runs/")

    configs["log_dir"] = configs["log_dir"].as_posix()
    configs["output_dir"] = configs["output_dir"].as_posix()
    configs.pop("output_root")
    configs.pop("log_root")
    configs["cache_root"] = configs["cache_root"].as_posix()

    trainer_config["callbacks"] = [
        init_setup_callback(configs),
        init_lr_monitor_callback(),
        ModelCheckpoint(dirpath=configs["output_dir"], save_top_k=-1, every_n_epochs=1),
    ]

    return trainer_config


def count_success(results):
    try:
        count = Counter(results)
        step_success = []
        for i in range(1, 6):
            n_success = sum(count[j] for j in reversed(range(i, 6)))
            sr = n_success / len(results)
            step_success.append(sr)
    except:
        import pdb

        pdb.set_trace()
    return step_success


def print_and_save(results, sequences, eval_result_path, epoch=None, sequence_ids=None):
    current_data = {}
    print(f"Results for Epoch {epoch}:")
    avg_seq_len = np.mean(results)
    chain_sr = {i + 1: sr for i, sr in enumerate(count_success(results))}
    print(f"Average successful sequence length: {avg_seq_len}")
    print("Success rates for i instructions in a row:")
    for i, sr in chain_sr.items():
        print(f"{i}: {sr * 100:.1f}%")

    cnt_success = Counter()
    cnt_fail = Counter()

    for result, (_, sequence) in zip(results, sequences):
        for successful_tasks in sequence[:result]:
            cnt_success[successful_tasks] += 1
        if result < len(sequence):
            failed_task = sequence[result]
            cnt_fail[failed_task] += 1

    total = cnt_success + cnt_fail
    task_info = {}
    for task in total:
        task_info[task] = {"success": cnt_success[task], "total": total[task]}
        print(
            f"{task}: {cnt_success[task]} / {total[task]} |  SR: {cnt_success[task] / total[task] * 100:.1f}%"
        )

    data = {
        "avg_seq_len": avg_seq_len,
        "chain_sr": chain_sr,
        "task_info": task_info,
        "num_sequences": len(results),
        "results": [int(r) for r in results],
    }
    if sequence_ids is not None:
        data["sequence_ids"] = [int(i) for i in sequence_ids]

    current_data[epoch] = data

    print()
    previous_data = {}
    json_data = {**previous_data, **current_data}
    # Atomic replace: other ranks poll this file to build the overall summary.
    tmp_path = f"{eval_result_path}.tmp"
    with open(tmp_path, "w") as file:
        json.dump(json_data, file)
    os.replace(tmp_path, eval_result_path)
    print(
        f"Best model: epoch {max(json_data, key=lambda x: json_data[x]['avg_seq_len'])} "
        f"with average sequences length of {max(map(lambda x: x['avg_seq_len'], json_data.values()))}"
    )


def _rank_result_path(eval_log_dir, rank):
    return os.path.join(eval_log_dir, f"results_calvin_rand-{rank}.json")


def _legacy_sequence_results(entry):
    """Rebuild per-sequence lengths from avg_seq_len/chain_sr (JSONs written before `results` was stored)."""
    total_success = sum(int(v["success"]) for v in entry["task_info"].values())
    avg_seq_len = float(entry["avg_seq_len"])
    if avg_seq_len <= 0:
        return None
    n = int(round(total_success / avg_seq_len))
    chain_sr = entry["chain_sr"]
    # at_least[i] = #sequences with length >= i; chain_sr * n is an integer up to float error.
    at_least = [n] + [int(round(float(chain_sr[str(i)]) * n)) for i in range(1, 6)] + [0]
    results = []
    for length in range(6):
        results.extend([length] * (at_least[length] - at_least[length + 1]))
    return results


def load_rank_results(eval_log_dir, world_size):
    """Per-rank (results, entry) pairs, or None while any rank's JSON is missing or unreadable."""
    loaded = []
    for rank in range(world_size):
        try:
            with open(_rank_result_path(eval_log_dir, rank)) as f:
                payload = json.load(f)
        except (OSError, ValueError):
            return None
        entry = next(iter(payload.values()))
        results = entry.get("results")
        legacy = results is None
        if legacy:
            results = _legacy_sequence_results(entry)
            if results is None:
                return None
        loaded.append(([int(r) for r in results], entry, legacy))
    return loaded


def write_overall_success_rate(eval_log_dir, world_size, expected_num_sequences=None):
    """Combine all ranks' results into success_rate_overall.txt (+ results_calvin_overall.json).

    Returns False when some rank has not written its JSON yet, so every rank can
    call this after its own save and the last one to finish produces the file.
    """
    loaded = load_rank_results(eval_log_dir, world_size)
    if loaded is None:
        return False

    results = [r for rank_results, _, _ in loaded for r in rank_results]
    n = len(results)
    if n == 0:
        return False
    avg_seq_len = float(np.mean(results))
    chain_sr = count_success(results)
    length_hist = Counter(results)

    task_success = Counter()
    task_total = Counter()
    for _, entry, _ in loaded:
        for task, info in entry["task_info"].items():
            task_success[task] += int(info["success"])
            task_total[task] += int(info["total"])

    lines = [
        "CALVIN overall success rate (all ranks combined)",
        f"ranks: {world_size} | sequences: {n}"
        + (f" (expected {expected_num_sequences})" if expected_num_sequences is not None else ""),
        f"avg_seq_len: {avg_seq_len:.4f}",
        "chain_sr: " + "".join(f"{sr:.3f} | " for sr in chain_sr),
        "sequences by achieved length (0..5): "
        + " ".join(str(length_hist.get(i, 0)) for i in range(6)),
        "per-rank: "
        + " | ".join(
            f"rank {rank}: n={len(rank_results)} avg={np.mean(rank_results):.3f} "
            f"ch5={sum(r == 5 for r in rank_results) / len(rank_results):.3f}"
            for rank, (rank_results, _, _) in enumerate(loaded)
        ),
    ]
    if any(legacy for _, _, legacy in loaded):
        lines.append("note: per-sequence lengths reconstructed from avg_seq_len/chain_sr for ranks saved without `results`")
    lines.append("per-task:")
    for task in sorted(task_total, key=lambda t: task_success[t] / task_total[t]):
        lines.append(
            f"  {task}: {task_success[task]}/{task_total[task]} | "
            f"SR: {task_success[task] / task_total[task] * 100:.1f}%"
        )

    overall = {
        "num_ranks": world_size,
        "num_sequences": n,
        "expected_num_sequences": expected_num_sequences,
        "avg_seq_len": avg_seq_len,
        "chain_sr": {i + 1: sr for i, sr in enumerate(chain_sr)},
        "length_hist": {i: length_hist.get(i, 0) for i in range(6)},
        "task_info": {
            t: {"success": task_success[t], "total": task_total[t]} for t in task_total
        },
        "per_rank": [
            {
                "rank": rank,
                "num_sequences": len(rank_results),
                "avg_seq_len": float(np.mean(rank_results)),
                "results": rank_results,
                "sequence_ids": entry.get("sequence_ids"),
            }
            for rank, (rank_results, entry, _) in enumerate(loaded)
        ],
    }
    txt_path = os.path.join(eval_log_dir, "success_rate_overall.txt")
    json_path = os.path.join(eval_log_dir, "results_calvin_overall.json")
    for path, writer in (
        (txt_path, lambda f: f.write("\n".join(lines) + "\n")),
        (json_path, lambda f: json.dump(overall, f, indent=2)),
    ):
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w") as f:
            writer(f)
        os.replace(tmp_path, path)
    print("\n".join(lines))
    return True


def alpha2rotm(a):
    """Alpha euler angle to rotation matrix."""
    rotm = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return rotm


def beta2rotm(b):
    """Beta euler angle to rotation matrix."""
    rotm = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return rotm


def gamma2rotm(c):
    """Gamma euler angle to rotation matrix."""
    rotm = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rotm


def euler2rotm(euler_angles):
    """Euler angle (ZYX) to rotation matrix."""
    alpha = euler_angles[0]
    beta = euler_angles[1]
    gamma = euler_angles[2]

    rotm_a = alpha2rotm(alpha)
    rotm_b = beta2rotm(beta)
    rotm_c = gamma2rotm(gamma)

    rotm = rotm_c @ rotm_b @ rotm_a

    return rotm


def isRotm(R):
    # Checks if a matrix is a valid rotation matrix.
    # Forked from Andy Zeng
    Rt = np.transpose(R)
    shouldBeIdentity = np.dot(Rt, R)
    I = np.identity(3, dtype=R.dtype)
    n = np.linalg.norm(I - shouldBeIdentity)
    return n < 1e-6


def rotm2euler(R):
    # Forked from: https://learnopencv.com/rotation-matrix-to-euler-angles/
    # R = Rz * Ry * Rx
    assert isRotm(R)
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0

    # (-pi , pi]
    while x > np.pi:
        x -= 2 * np.pi
    while x <= -np.pi:
        x += 2 * np.pi
    while y > np.pi:
        y -= 2 * np.pi
    while y <= -np.pi:
        y += 2 * np.pi
    while z > np.pi:
        z -= 2 * np.pi
    while z <= -np.pi:
        z += 2 * np.pi
    return np.array([x, y, z])


if __name__ == "__main__":
    import argparse
    import glob

    parser = argparse.ArgumentParser(
        description="Combine per-rank results_calvin_rand-*.json into success_rate_overall.txt"
    )
    parser.add_argument("eval_log_dir")
    parser.add_argument(
        "--world_size",
        type=int,
        default=None,
        help="Number of ranks; defaults to the number of results_calvin_rand-*.json files.",
    )
    parser.add_argument("--expected_num_sequences", type=int, default=None)
    cli_args = parser.parse_args()
    world_size = cli_args.world_size or len(
        glob.glob(os.path.join(cli_args.eval_log_dir, "results_calvin_rand-*.json"))
    )
    if not write_overall_success_rate(
        cli_args.eval_log_dir, world_size, cli_args.expected_num_sequences
    ):
        raise SystemExit(
            f"incomplete: expected {world_size} readable results_calvin_rand-*.json in {cli_args.eval_log_dir}"
        )
