#!/usr/bin/env python3
"""BloodVector benchmark: Blood HNSW vs pure-Python HNSW vs numpy brute force.

Runs three implementations on the same clustered dataset (default 20,000 x 64d, 64
clusters, seed 7777) and prints a markdown table + writes bench/results.json.

  blood_hnsw   - `./app bench n dims` (native Blood HNSW, f32 cosine, ef=64, k=10,
                 efConstruction=200, M=16/M0=32), 3 sequential runs, median.
  python_hnsw  - bench/baseline.py hnsw: pure-stdlib port of the same algorithm and
                 parameters; 3 independent runs (executed concurrently, one core each).
  numpy_brute  - bench/baseline.py brute: vectorised exact cosine search over the full
                 matrix (the "fast exact ceiling"); 3 sequential runs, median.

Run with the benchmark venv:
    ~/.hermes/cache/scratch/bench-venv/bin/python bench/bench.py
"""
import argparse
import concurrent.futures
import datetime
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
DEFAULT_BIN = ROOT / "app"
NQ = 100
K = 10
EF = 64
SEED = 7777


def run_cmd(cmd, cwd=None):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed ({p.returncode}):\n{p.stderr[-2000:]}")
    lines = [ln for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"no JSON in output of {cmd}: {p.stdout[:500]} {p.stderr[:500]}")
    d = json.loads(lines[-1])
    d["wall_ns"] = int(wall * 1e9)
    return d


def host_info(blood_ver):
    cpu = platform.processor() or "unknown"
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        for ln in out.splitlines():
            if ln.startswith("Model name:"):
                cpu = ln.split(":", 1)[1].strip()
    except Exception:
        pass
    mem_gb = None
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    mem_gb = round(int(ln.split()[1]) / 1048576.0, 1)
    except Exception:
        pass
    try:
        import numpy
        npv = numpy.__version__
    except Exception:
        npv = None
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "kernel": platform.release(),
        "cpu_model": cpu,
        "cpus": os.cpu_count(),
        "mem_gb": mem_gb,
        "blood_version": blood_ver,
        "python": platform.python_version(),
        "numpy": npv,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def median_metrics(runs):
    keys = ["build_ns", "query_ns_total", "qps", "p50_ns", "p95_ns", "recall_at_10",
            "exact_query_ns_total", "memory_bytes", "peak_rss_bytes", "max_level",
            "quantized_query_ns_total", "recall_at_10_int8"]
    out = {}
    for k in keys:
        vals = [r[k] for r in runs if k in r and r[k] is not None]
        if vals:
            out[k] = statistics.median(vals)
    return out


def fmt_ms(ns):
    return "n/a" if ns is None else f"{ns / 1e6:.3f}"


def fmt_mem(v):
    if v is None:
        return "n/a"
    return f"{v / 1048576.0:.1f} MB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--dims", type=int, default=64)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--bin", default=str(DEFAULT_BIN))
    ap.add_argument("--out", default=str(BENCH / "results.json"))
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--clusters", type=int, default=None)
    args = ap.parse_args()
    if args.clusters is None:
        args.clusters = 64 if args.n >= 640 else 16
    if args.runs < 3:
        print("note: brief asks for >= 3 runs; running", args.runs, file=sys.stderr)

    try:
        import numpy  # noqa: F401
    except ImportError:
        print(f"error: {sys.executable} has no numpy; run with the bench venv python", file=sys.stderr)
        sys.exit(2)

    blood_ver = None
    blood_exe = "blood"
    for cand in [os.path.expanduser("~/.blood/bin/blood"), "blood"]:
        try:
            r = subprocess.run([cand, "--version"], capture_output=True, text=True)
            if r.returncode == 0:
                blood_ver = r.stdout.strip()
                blood_exe = cand
                break
        except Exception:
            continue
    _ = blood_exe
    host = host_info(blood_ver)
    print(f"host: {host['cpu_model']} x{host['cpus']} / {host['mem_gb']} GB / {host['platform']}")
    print(f"blood: {blood_ver}   python: {host['python']}   numpy: {host['numpy']}")
    print(f"dataset: n={args.n} dims={args.dims} clusters={args.clusters} nq={NQ} k={K} ef={EF} seed={SEED} metric=cosine")
    print(f"runs: {args.runs} per implementation (median reported)\n")

    py = sys.executable
    checksums = {}

    # 1. Blood HNSW (sequential runs for clean timings)
    blood_runs = []
    if not args.baseline_only:
        for i in range(args.runs):
            d = run_cmd([args.bin, "bench", str(args.n), str(args.dims)], cwd=str(ROOT))
            checksums.setdefault("blood_hnsw", set()).add(d["dataset_checksum"])
            blood_runs.append(d)
            print(f"  blood_hnsw run {i + 1}/{args.runs}: build {d['build_ns'] / 1e9:.2f}s qps {d['qps']:.0f} recall {d['recall_at_10']:.3f}", flush=True)

    # 2. Pure-Python HNSW: independent processes, run concurrently (one core each)
    py_hnsw_runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.runs) as ex:
        futs = [ex.submit(run_cmd, [py, str(BENCH / "baseline.py"), "hnsw", str(args.n), str(args.dims), str(args.clusters)], str(ROOT))
                for _ in range(args.runs)]
        for i, f in enumerate(futs):
            d = f.result()
            checksums.setdefault("python_hnsw", set()).add(d["dataset_checksum"])
            py_hnsw_runs.append(d)
            print(f"  python_hnsw run {i + 1}/{args.runs}: build {d['build_ns'] / 1e9:.2f}s qps {d['qps']:.0f} recall {d['recall_at_10']:.3f}", flush=True)

    # 3. numpy brute force (sequential; cheap)
    brute_runs = []
    for i in range(args.runs):
        d = run_cmd([py, str(BENCH / "baseline.py"), "brute", str(args.n), str(args.dims), str(args.clusters)], str(ROOT))
        checksums.setdefault("numpy_brute", set()).add(d["dataset_checksum"])
        brute_runs.append(d)
        print(f"  numpy_brute run {i + 1}/{args.runs}: build {d['build_ns'] / 1e9:.3f}s qps {d['qps']:.0f} recall {d['recall_at_10']:.3f}", flush=True)

    all_sums = set().union(*checksums.values()) if checksums else set()
    if len(all_sums) != 1:
        print(f"warning: dataset checksums differ across implementations: {checksums}", file=sys.stderr)

    groups = {}
    res = {}
    if blood_runs:
        res["blood_hnsw"] = {"median": median_metrics(blood_runs), "runs": blood_runs}
    res["python_hnsw"] = {"median": median_metrics(py_hnsw_runs), "runs": py_hnsw_runs}
    res["numpy_brute"] = {"median": median_metrics(brute_runs), "runs": brute_runs}

    print("\nMeasured on this host (median of %d runs):" % args.runs)
    print("| implementation | build (s) | query QPS | p50 (ms) | p95 (ms) | recall@10 | memory |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    labels = {
        "blood_hnsw": "Blood HNSW (native)",
        "python_hnsw": "Python HNSW (stdlib)",
        "numpy_brute": "numpy brute force (exact)",
    }
    for key in ["blood_hnsw", "python_hnsw", "numpy_brute"]:
        if key not in res:
            continue
        m = res[key]["median"]
        mem = m.get("memory_bytes", m.get("peak_rss_bytes"))
        print(f"| {labels[key]} | {m['build_ns'] / 1e9:.2f} | {m['qps']:.0f} | {fmt_ms(m['p50_ns'])} | {fmt_ms(m['p95_ns'])} | {m['recall_at_10']:.3f} | {fmt_mem(mem)} |")
    if "blood_hnsw" in res:
        m = res["blood_hnsw"]["median"]
        if "exact_query_ns_total" in m:
            eq = m["exact_query_ns_total"]
            print(f"\nBlood exact brute force inside the binary: {eq / 1e6:.1f} ms for {NQ} queries "
                  f"({NQ * 1e9 / eq:.0f} QPS); quantized int8 recall {m.get('recall_at_10_int8', 0):.3f}.")
        print(f"Blood memory_bytes is engine accounting; Python memory is process peak RSS.")

    doc = {
        "host": host,
        "dataset": {"n": args.n, "dims": args.dims, "clusters": args.clusters, "nq": NQ, "k": K,
                    "ef": EF, "seed": SEED, "metric": "cosine",
                    "dataset_checksum": next(iter(all_sums)) if len(all_sums) == 1 else None},
        "runs": args.runs,
        "labels": labels,
        "methodology": (
            "Same generated clustered dataset (bit-identical checksum across implementations). "
            "Each implementation is run 3 times; the table reports the median. Blood runs and "
            "numpy brute force run sequentially. The 3 Python HNSW runs are separate processes "
            "executed concurrently (one core each on an 8-core host)."
        ),
        "results": res,
    }
    out = pathlib.Path(args.out)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
