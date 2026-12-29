#!/usr/bin/env python3
"""Compute normalization statistics, state/action histograms and the matching lowdim cache."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ROOT = REPO / "playground" / "Datasets" / "lowdim" / (os.getenv("PIM_DATA_VERSION") or HERE.name)


def bootstrap():
    """Use the same Python environment as training, even from a bare SSH shell."""
    python = Path("/robot/robot-research-exp-0/user/cjy/miniforge3/envs/pim03-cot/bin/python")
    if not python.is_file():
        raise SystemExit(f"Missing shared training environment at {python}")
    os.environ.update(PYTHONPATH=str(REPO), PIM_VERSION_DIR=str(HERE), PIM_VERSION=HERE.name,
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
                      NO_ALBUMENTATIONS_UPDATE="1", CUDA_VISIBLE_DEVICES="")
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        os.environ.pop(name, None)
    if Path(sys.prefix).resolve() != python.parent.parent.resolve() and not python.samefile(sys.executable):
        os.execv(str(python), [str(python), "-Bu", str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.path.insert(0, str(REPO))


MANIFEST = "prepared.json"
CONTROLS = ("index.json", "dataset_statistics.json", "lowdim/COMPLETE")


def resources():
    """Respect both CPU affinity and container quotas, including a shared host."""
    cpus = len(os.sched_getaffinity(0))
    cg = Path("/sys/fs/cgroup")
    cpu = cg / "cpu.max"
    if cpu.is_file():
        quota, period = cpu.read_text().split()
        if quota != "max":
            cpus = min(cpus, math.ceil(int(quota) / int(period)))
    available = next(int(s.split()[1]) * 1024 for s in Path("/proc/meminfo").read_text().splitlines()
                     if s.startswith("MemAvailable:"))
    cap = cg / "memory.max"
    if cap.is_file() and cap.read_text().strip() != "max":
        used = int((cg / "memory.current").read_text())
        stats = dict(line.split() for line in (cg / "memory.stat").read_text().splitlines())
        available = min(available, int(cap.read_text()) - used + int(stats.get("inactive_file", 0)))
    return max(1, cpus), max(0, available)


def parallelism(frames, rank, nodes, workers=None, threads=None):
    """Reserve 25% headroom. Extraction and statistics use separate pools."""
    from starVLA.dataloader.v00_eef_lerobot import _balanced_shard

    cpus, available = resources()
    gib = 1024**3
    budget = int(0.75 * available)
    # Streaming statistics need 80 MiB of histograms plus IPC, arrays and library overhead.
    workers = workers or min(cpus, max(1, budget // gib))
    threads = threads or min(4, cpus)
    readers = min(workers, max(1, cpus // threads))
    if frames:
        mine = _balanced_shard(frames, rank, nodes)
        # Up to 32 float64 columns. Allow room for comparisons, Arrow and temporary arrays.
        reserved = 0
        for i, idx in enumerate(mine[:readers]):
            reserved += gib + frames[idx] * 32 * 8 * 3
            if reserved > budget:
                readers = max(1, i)
                break
    print(f"[stats] node {rank}/{nodes}, {cpus} CPUs, {available/gib:.1f} GiB available, "
          f"extraction <= {readers} x {threads}, statistics <= {workers} processes", flush=True)
    return dict(workers=workers, threads=threads, extract_workers=readers)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata_digest(settings):
    """Catch new/removed roots and metadata changes without reading videos or data shards."""
    from starVLA.dataloader.v00_eef_lerobot import source_roots

    def stamp(path):
        stat = path.stat()
        return str(path), stat.st_size, stat.st_mtime_ns

    def describe(job):
        root, spec, layout = job
        meta = root / "meta"
        files = sorted((meta / "episodes").rglob("*.parquet"))
        if spec == "rebuild":
            files.append(meta / "tasks.parquet")
        if isinstance(spec, dict):
            files.append(root / spec["episode_map"])
        if layout == "rh20t":
            files.append(root / "provenance/episode_index_map.parquet")
        if layout == "robocoin":
            files.append(root / "feature_registry.json")
        link = os.readlink(root / "videos") if layout == "galbot" else None
        return str(root), sha256(meta / "info.json"), link, [stamp(p) for p in files]

    jobs, extra = [], []
    for source, roots in zip(settings["sources"], source_roots(settings)):
        if source.get("segments_dir"):
            from starVLA.dataloader.v00_segments import index_files
            extra.extend((str(p), sha256(p)) for p in index_files(source["segments_dir"]))
        spec = source.get("episode_source")
        jobs.extend((root, spec, source.get("video_layout")) for root in roots)
        if isinstance(spec, dict):
            extra.extend(stamp(p) for p in sorted(Path(spec["backup_episodes"]).rglob("*.parquet")))
    with ThreadPoolExecutor(16) as pool:
        snapshot = [list(pool.map(describe, jobs)), extra]
    return hashlib.sha256(json.dumps(snapshot).encode()).hexdigest()


def read_index(root, data_cfg):
    from starVLA.dataloader.v00_eef_lerobot import fingerprint, source_settings, INDEX_VERSION

    index = json.loads((root / "index.json").read_text())
    marker = json.loads((root / "lowdim/COMPLETE").read_text())
    stats = json.loads((root / "dataset_statistics.json").read_text())
    key = data_cfg.stats_key
    expected = fingerprint(source_settings(data_cfg))
    if (index["version"] != INDEX_VERSION or index["fingerprint"] != expected
            or fingerprint(index["settings"]) != expected
            or marker["fingerprint"] != expected or index["stats_key"] != key):
        raise ValueError("prepared index is incompatible with the current data configuration")
    if stats[key]["num_transitions"] != index["total_frames"] or index["total_frames"] < 1:
        raise ValueError("statistics do not match index frame count")
    return index


def lowdim_files(root, index):
    from starVLA.dataloader.v00_eef_lerobot import lowdim_paths

    return [p for s in index["sources"] for m in s["subsets"] for p in lowdim_paths(m, root / "lowdim")]


def seal(root, data_cfg, metadata):
    """The manifest is the last file published. Hash bulk files once on the cheap node."""
    from starVLA.dataloader.v00_eef_lerobot import write_atomic

    index = read_index(root, data_cfg)

    def entry(path):
        st = path.stat()
        return path.name, [st.st_size, st.st_mtime_ns, sha256(path)]

    with ThreadPoolExecutor(12) as pool:
        files = dict(pool.map(entry, lowdim_files(root, index)))
    marker = json.loads((root / "lowdim/COMPLETE").read_text())
    if not files or sum(x[0] for x in files.values()) != marker["bytes"]:
        raise ValueError("incomplete lowdim cache")
    if metadata != metadata_digest(index["settings"]):
        raise ValueError("source metadata changed during preparation")
    manifest = dict(metadata=metadata, controls={name: sha256(root / name) for name in CONTROLS}, files=files)
    write_atomic(root / MANIFEST, json.dumps(manifest, sort_keys=True) + "\n")


def checked_cache(root, data_cfg):
    manifest = json.loads((root / MANIFEST).read_text())
    if manifest["controls"] != {name: sha256(root / name) for name in CONTROLS}:
        raise ValueError("index, stats or COMPLETE checksum mismatch")
    index = read_index(root, data_cfg)
    expected = {p.name for p in lowdim_files(root, index)}
    if expected != set(manifest["files"]):
        raise ValueError("incomplete lowdim file manifest")

    def verify_file(item):
        name, (size, mtime, digest) = item
        st = (root / "lowdim" / name).stat()
        # Cross-cluster mounts can report a different mtime for identical bytes.
        if st.st_size != size or (st.st_mtime_ns != mtime and sha256(root / "lowdim" / name) != digest):
            raise ValueError(f"lowdim file changed after preparation: {name}")

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(verify_file, manifest["files"].items()))
    return index, manifest["metadata"]


def validate(root, data_cfg):
    index, metadata = checked_cache(root, data_cfg)
    if metadata_digest(index["settings"]) != metadata:
        raise ValueError("source metadata changed after preparation")
    print(f'[data] verified {index["total_frames"]:,} frames, {len(index["skipped"])} skipped subsets')
    return index


def save_plots(root, data_cfg, histograms, output_dir):
    from starVLA.dataloader.v00_histogram import plot_distributions

    stats = json.loads((root / "dataset_statistics.json").read_text())[data_cfg.stats_key]
    plot_distributions(histograms, stats, data_cfg.get("action_representation") or "abs", output_dir)


def plot_only(root, data_cfg, workers, output_dir):
    """Reconstruct missing histograms using only the prepared lowdim arrays, never the videos."""
    import multiprocessing
    import matplotlib.figure  # Fail before a full cache scan if plotting is unavailable.
    from starVLA.dataloader import v00_eef_lerobot as data
    from starVLA.dataloader.v00_histogram import empty_histograms, merge_sparse

    with (root / ".prepare.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        index = validate(root, data_cfg)
        settings = index["settings"]
        if settings.get("stats_quantile_method") != "histogram":
            raise ValueError("--plot-only requires a cache built with stats_quantile_method: histogram")
        metas = [m for s in index["sources"] for m in s["subsets"]]
        metas.sort(key=lambda m: m["frames"], reverse=True)
        jobs = ((i, m, root / data.LOWDIM_DIR, settings, 0, m["episodes"]) for i, m in enumerate(metas))
        histograms = empty_histograms(data.DIM)
        total, done, last = index["total_frames"], 0, time.monotonic()
        print(f"[stats] Reading {total:,} cached frames with {workers} process(es)", flush=True)
        with multiprocessing.get_context("fork").Pool(min(workers, len(metas))) as pool:
            for _, frames, _, samples in pool.imap_unordered(data._stats_piece, jobs):
                merge_sparse(histograms, samples)
                done += frames
                if done == total or time.monotonic() - last >= 60:
                    last = time.monotonic()
                    print(f"[stats] {done:,}/{total:,} frames ({done / total:.1%})", flush=True)
        if done != total:
            raise ValueError(f"Incomplete histogram: {done}/{total} frames")
        save_plots(root, data_cfg, histograms, output_dir)


@contextmanager
def writer_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another job is preparing or staging {root}") from exc
        yield


def job_topology():
    # The scheduler publishes the current job in PID 1. An SSH shell may have stale values.
    fields = Path("/proc/1/environ").read_bytes().split(b"\0")

    def setting(name):
        prefix = name.encode() + b"="
        value = next((item[len(prefix):].decode() for item in fields if item.startswith(prefix)), os.getenv(name))
        if not value:
            raise SystemExit(f"--multinode requires scheduler setting {name}")
        return value

    nodes, rank = int(setting("PET_NNODES")), int(setting("PET_NODE_RANK"))
    if not 0 <= rank < nodes:
        raise ValueError(f"Invalid node rank {rank}/{nodes}")
    if nodes == 1:
        return rank, nodes, None
    # One CPU coordinator per node. Release the rendezvous port before Accelerate starts.
    from torch.distributed import TCPStore
    store = TCPStore(setting("MASTER_ADDR"), int(setting("MASTER_PORT")), nodes, rank == 0,
                     timeout=timedelta(minutes=10))
    return rank, nodes, store


def wait_for(store, keys):
    """Wait on this invocation's store only. Surface peer failures during long builds."""
    deadline = time.monotonic() + 12 * 3600
    while not store.check(keys):
        if store.check(["failed"]):
            raise RuntimeError("Statistics failed on node " + store.get("failed").decode())
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for {keys}")
        time.sleep(1)


def prepare(root, data_cfg, *, topology=(0, 1, None), workers=None, threads=None, plot_dir=None):
    from starVLA.dataloader import v00_eef_lerobot as data

    rank, nodes, store = topology
    start = time.monotonic()
    settings = data.source_settings(data_cfg)
    try:
        with (writer_lock(root) if rank == 0 else nullcontext()), (
            tempfile.TemporaryDirectory(prefix=".build-", dir=root) if rank == 0 else nullcontext()
        ) as tmp:
            if rank == 0:
                work = Path(tmp)
                metadata = metadata_digest(settings)
                data.plan(data_cfg, work)
                (root / MANIFEST).unlink(missing_ok=True)
                if store is not None:
                    store.set("work", work.name)
            else:
                wait_for(store, ["work"])
                work = root / store.get("work").decode()
            plan = json.loads((work / "plan.json").read_text())
            if plan["fingerprint"] != data.fingerprint(settings) or plan["stats_key"] != data_cfg.stats_key:
                raise ValueError("Data configuration does not match the preparation plan")
            limits = parallelism(plan.get("expected_frames"), rank, nodes, workers, threads)
            data.build(root, work, shard=rank, num_shards=nodes, **limits)
            if store is not None:
                store.set(f"done-{rank}", "1")
            if rank == 0:
                if store is not None:
                    wait_for(store, [f"done-{i}" for i in range(nodes)])
                histograms = data.finalize(root, work, num_shards=nodes)
                print("[data] Checking source metadata and hashing prepared files...", flush=True)
                seal(root, data_cfg, metadata)
                if histograms is not None:
                    try:
                        save_plots(root, data_cfg, histograms, plot_dir or root)
                    except Exception as exc:
                        # Figures are optional diagnostics, never a prerequisite for training.
                        print(f"[stats] WARNING: plots may be stale ({exc}). Retry with --plot-only.", file=sys.stderr)
        # Release the writer lock before peers try to take shared locks for staging.
        if store is not None:
            if rank == 0:
                store.set("ready", "1")
                wait_for(store, [f"ack-{i}" for i in range(1, nodes)])
            else:
                wait_for(store, ["ready"])
                store.set(f"ack-{rank}", "1")
    except BaseException:
        if store is not None:
            try:
                store.set("failed", str(rank))
            except RuntimeError:
                pass  # The coordinator may already have exited.
        raise
    print(f"[data] Ready at {root} in {(time.monotonic() - start) / 60:.1f} min")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multinode", action="store_true", help="run once on each node of the same training job")
    parser.add_argument("--workers", type=int, help="statistics processes per node (default: auto)")
    parser.add_argument("--threads", type=int, help="Parquet reader threads per extraction process (default: up to 4)")
    parser.add_argument("--check", action="store_true", help="only validate an existing shared cache")
    parser.add_argument("--plot-only", action="store_true",
                        help="read all cached lowdim frames to plot without rebuilding (single node, default 1 worker)")
    parser.add_argument("--plot-dir", type=Path, help="PNG output directory (default: next to dataset_statistics.json)")
    parser.add_argument("--world-size", type=int, help="validate the training batch before any work")
    parser.add_argument("overrides", nargs=argparse.REMAINDER, help="training overrides after --")
    args = parser.parse_args()
    if args.plot_only and (args.check or args.multinode):
        parser.error("--plot-only cannot be combined with --check or --multinode")
    if any(x is not None and x <= 0 for x in (args.workers, args.threads)):
        parser.error("workers and threads must be positive")
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(HERE / "groundingpipi05_eef20_full.yaml")
    overrides = args.overrides
    if overrides and overrides[0] == "--":
        overrides = overrides[1:]
    if overrides:
        from starVLA.training.trainer_utils.trainer_tools import normalize_dotlist_args
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(normalize_dotlist_args(overrides)))
    if args.world_size is not None:
        from starVLA.training.trainer_utils.batch_size import resolve_batch_size
        try:
            micro = resolve_batch_size(cfg, args.world_size)
        except ValueError as exc:
            raise SystemExit(f"[batch] {exc}") from exc
        print(f"[batch] {args.world_size} processes x {micro} samples = {args.world_size * micro}", flush=True)
    if args.check:
        try:
            if not (ROOT / MANIFEST).is_file():
                raise ValueError(f"{ROOT} is absent or unfinished")
            if os.getenv("PIM_PREFETCH_BENCH") == "1":
                # Benchmark the published episode map, not a newly built one.
                # stage_lowdim verifies all file hashes before exposing COMPLETE.
                snapshot = REPO / "playground/Checkpoints/pim_0.3_cot_noagibot/prepared.json"
                if (ROOT / MANIFEST).read_bytes() != snapshot.read_bytes():
                    raise ValueError("benchmark cache differs from the original run")
                checked_cache(ROOT, cfg.datasets.vla_data)
                print(f"[benchmark] Pinned lowdim manifest {sha256(snapshot)}, live videos and CoT")
            else:
                validate(ROOT, cfg.datasets.vla_data)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"[data] {exc}. Run python3 examples/Pretrain/{HERE.name}/compute_norm_stats.py") from exc
        return
    if args.plot_only:
        plot_only(ROOT, cfg.datasets.vla_data, args.workers or 1, args.plot_dir or ROOT)
        return
    prepare(ROOT, cfg.datasets.vla_data, topology=job_topology() if args.multinode else (0, 1, None),
            workers=args.workers, threads=args.threads, plot_dir=args.plot_dir)


if __name__ == "__main__":
    bootstrap()
    main()
