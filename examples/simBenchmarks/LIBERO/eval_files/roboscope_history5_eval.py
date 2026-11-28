"""Smoke-test the history policy, then evaluate all four suites. Rerun to resume."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
STARVLA = HERE.parents[3]
ROOT = STARVLA.parents[1]
KIT = ROOT / "project/RoboScope-Kit"
SDK = KIT / "packages/roboscope-kit/src"
sys.path.insert(0, str(SDK))
from roboscope_kit.runtime.benchmark.cli import main as evaluate
from roboscope_kit.runtime.benchmark.queue import WorkQueue, atomic_json, item_filename
from roboscope_kit.runtime.benchmarks.libero.adapter import LiberoBenchmarkAdapter, write_libero_config
from roboscope_kit.runtime.benchmarks.libero_plus.adapter import LiberoPlusBenchmarkAdapter
from roboscope_kit.runtime.benchmarks.libero_plus.factory import LIBERO_PLUS_TASK_COUNTS

RUN = "groundingpipi05_libero_four_h32_history5_stride40_nocot_rgb_aug_causal_flash2_e10_b24_20261127_064057"
CHECKPOINT = STARVLA / "playground/Checkpoints" / RUN / "final_model/pytorch_model.pt"


def record_checkpoint(output):
    run = CHECKPOINT.parents[1]
    identity = {"checkpoint": str(CHECKPOINT), "seed": 7}
    for path in (CHECKPOINT, run / "config.yaml", run / "dataset_statistics.json"):
        with path.open("rb") as stream:
            identity[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    path = output / "provenance.json"
    if path.is_file() and json.loads(path.read_text()) != identity:
        raise ValueError(f"Saved results belong to different weights or normalization data: {output}")
    atomic_json(path, identity)


def resume_initializer(previous, suite):
    initialize = WorkQueue.initialize

    def restore(queue, items):
        # A new attempt has its own queue and logs. Preserve terminal episodes across attempts.
        saved = {}
        for folder in previous:
            for path in (folder / "queue/completed").glob("item-*.json"):
                saved[path.name] = path
        remaining = []
        for item in items:
            name = item_filename(item)
            if name not in saved:
                remaining.append(item)
                continue
            path = saved[name]
            row = json.loads(path.read_text())
            expected_id = f"task-{item.payload['task_id']:04d}-episode-{item.payload['start_episode']:04d}"
            if (row["item_id"] != item.item_id or row["metadata"]["suite"] != suite
                    or [r["record_id"] for r in row["records"]] != [expected_id]):
                raise ValueError(f"Mismatched saved episode in {path}")
        initialize(queue, remaining)
        for item in items:
            name = item_filename(item)
            if name in saved:
                os.link(saved[name], queue.completed_dir / name)
    return restore


def run_suite(bench, suite, smoke, gpus, output, episodes):
    label = "smoke" if smoke else suite
    directory = output / label
    directory.mkdir(exist_ok=True)
    previous = sorted(directory.glob("attempt-*"))
    expected = 1 if smoke else (LIBERO_PLUS_TASK_COUNTS[suite] if bench == "libero_plus" else 10 * episodes)

    def read_result(folder):
        result = json.loads((folder / "result.json").read_text())
        totals = result["result"]
        trials = 1 if smoke else episodes
        tasks = result["official_result"]["tasks"]
        if (totals["state"] != "complete" or totals["episodes"] != expected
                or totals["total_steps"] <= 0 or len(result["record_success"]) != expected
                or {r["task_id"] for r in tasks} != set(range(expected // trials))
                or any(r["episodes"] != trials for r in tasks)):
            raise RuntimeError(f"Incomplete evaluation in {folder}")
        if smoke:
            parity = json.loads((folder / "parity.json").read_text())
            if (not parity["native_inference_parity"] or parity["state_shape"] != [1, 8]
                    or parity["image_shapes"] != [[224, 448, 3]] * 5
                    or parity["action_shape"] != [32, 7]):
                raise RuntimeError(f"Unexpected native inference result in {folder}")
        return totals

    for folder in reversed(previous):
        if (folder / "result.json").exists() and (not smoke or (folder / "parity.json").exists()):
            return read_result(folder)
    attempt = directory / f"attempt-{len(previous) + 1:04d}"
    attempt.mkdir()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0] if smoke else ",".join(gpus)
    if smoke:
        os.environ["GROUNDINGPI_VERIFY_PATH"] = str(attempt / "parity.json")
    else:
        os.environ.pop("GROUNDINGPI_VERIFY_PATH", None)
    command = [
        "--benchmark", bench, "--suite", suite, "--checkpoint-source", str(CHECKPOINT),
        "--output-dir", str(attempt), "--benchmark-manifest", str(output / "benchmark.json"),
        "--policy-config", str(output / "policy.json"),
    ]
    command += ["--quick-test"] if smoke else [
        "--episodes", str(episodes), "--concurrency", str(len(gpus)), "--replicas", str(len(gpus))
    ]
    print(f"Starting {bench}/{label}, expected {expected} episodes. Logs in {attempt}", flush=True)
    adapter = LiberoPlusBenchmarkAdapter if bench == "libero_plus" else LiberoBenchmarkAdapter
    native_worker = adapter.worker_process

    def worker_process(self, context):
        spec = native_worker(self, context)
        python, flag, module, *args = spec.command
        if (flag, module) != ("-m", "roboscope_kit.runtime.benchmarks.libero.worker"):
            raise ValueError(f"Unexpected RoboScope worker entry point: {spec.command[:3]}")
        return replace(spec, command=(python, "-X", "faulthandler", str(HERE / "roboscope_history5_worker.py"), *args))

    with patch.object(WorkQueue, "initialize", resume_initializer([] if smoke else previous, suite)), \
            patch.object(adapter, "worker_process", worker_process):
        if evaluate(command):
            raise RuntimeError(f"RoboScope evaluation failed in {attempt}")
    return read_result(attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["libero", "libero_plus"])
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--gpus", help="comma-separated GPU indices (defaults to CUDA_VISIBLE_DEVICES if set)")
    args = parser.parse_args()
    plus = args.benchmark == "libero_plus"
    default_gpus = "4,5,6,7" if plus else "2,3"
    gpus = (args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES") or default_gpus).split(",")
    if not all(g.isdigit() for g in gpus) or len(gpus) != len(set(gpus)):
        parser.error("--gpus requires distinct numeric GPU indices")
    CHECKPOINT.resolve(strict=True)
    output = CHECKPOINT.parents[1] / "eval" / f"roboscope_{args.benchmark}"
    output.mkdir(exist_ok=True, parents=True)
    lock = (output / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record_checkpoint(output)
    sim = ROOT / "simulation" / ("LIBERO-plus" if plus else "LIBERO")
    sim_python = ROOT / "envs" / ("libero-plus" if plus else "libero") / "bin/python"
    os.environ.update(
        STARVLA_ROOT=str(STARVLA), ROBOSCOPE_KIT_ROOT=str(KIT),
        PYTHONPATH=os.pathsep.join(map(str, (SDK, STARVLA))),
        HF_HOME="/share/project/robot-rfm/cache/huggingface", HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    # Use the RoboTwin driver cache when it matches this node's kernel driver.
    version = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0].strip()
    driver = ROOT / "experiments/roboscope-groundingpi/cache_20261110_170840/driver-libs/usr/lib/x86_64-linux-gnu"
    if (driver / f"libEGL_nvidia.so.{version}").is_file():
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(driver), os.environ.get("LD_LIBRARY_PATH")]))
    # Both conda simulators bundle GLVND. Use one dispatch library for MuJoCo and PyOpenGL.
    system = Path("/usr/lib/x86_64-linux-gnu")
    gl = [str(system / name) for name in ("libGLdispatch.so.0", "libEGL.so.1", "libGLX.so.0", "libGL.so.1")]
    os.environ["LD_PRELOAD"] = os.pathsep.join(filter(None, [*gl, os.environ.get("LD_PRELOAD")]))
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
    manifest = json.loads((KIT / "benchmarks" / args.benchmark / "benchmark-manifest.json").read_text())
    config = output / "sim/config.yaml"
    write_libero_config(config, sim)
    manifest["runtime"].update(python=str(sim_python), benchmark_root=str(sim), config_path=str(config))
    manifest["defaults"].update(chunk_size=1, seed=7, settle_steps=10, ready_timeout_s=900)
    atomic_json(output / "benchmark.json", manifest)
    atomic_json(output / "policy.json", {
        "schema_version": 2, "cwd": str(STARVLA),
        "command": [str(ROOT / "envs/starvla/bin/python"), str(HERE / "roboscope_history5_policy.py")],
    })
    episodes = 1 if plus else 50
    run_suite(args.benchmark, "libero_spatial", True, gpus, output, episodes)
    if args.smoke_only:
        return
    summary = {"checkpoint": str(CHECKPOINT), "seed": 7, "expected": 10030 if plus else 2000, "suites": {}}
    for suite in LIBERO_PLUS_TASK_COUNTS:
        summary["state"] = suite
        atomic_json(output / "summary.json", summary)
        summary["suites"][suite] = run_suite(args.benchmark, suite, False, gpus, output, episodes)
    total = sum(r["episodes"] for r in summary["suites"].values())
    successes = sum(r["successes"] for r in summary["suites"].values())
    if total != summary["expected"]:
        raise RuntimeError(f"Expected {summary['expected']} distinct episodes, got {total}")
    summary.update(state="complete", episodes=total, successes=successes, success_rate=successes / total)
    atomic_json(output / "summary.json", summary)


if __name__ == "__main__":
    main()
