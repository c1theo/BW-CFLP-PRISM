#!/usr/bin/env python3
"""
Benchmark & Controlled Equal-Time Ablation Runner for BW-CFLP-PRISM across ALL
120 Official Multi-Source CFLP Benchmarks:
  - 49 Official OR-Library instances (cap41..cap134 + capa/capb/capc x 4 caps, exact optima in capopt.txt)
  - 71 Official Holmberg (1999) instances (p1..p71 from locssall.zip)

Every emitted .cflp.json certificate is independently verified via verify_cflp.py
(demand equality sum_i x_{ij} == d_j, capacity bound sum_j x_{ij} <= s_i y_i,
x_{ij} >= 0, zero closed-facility flow, exact cost parity).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List

from verify_cflp import CFLPInstance, load_instance_from_meta, verify_cflp_solution

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REGISTRY_PATH = DATA_DIR / "cflp_registry.json"
RESULTS_DIR = ROOT / "results"


def default_exe() -> Path:
    return ROOT / ("bw_cflp_prism.exe" if platform.system().lower().startswith("win") else "bw_cflp_prism")


def run_one(
    exe: Path,
    meta: Dict,
    inst: CFLPInstance,
    mode: str,
    time_limit: float,
    threads: int,
    seed: int,
    cert_path: Path,
) -> Dict:
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "orlib" if meta["suite"] == "ORLIB_CAP" else "holmberg"
    cmd = [
        str(exe),
        "--file", str(DATA_DIR / meta["source_file"]),
        "--format", fmt,
        "--name", meta["name"],
        "--mode", mode,
        "--time", f"{time_limit:.3f}",
        "--threads", str(threads),
        "--seed", str(seed),
        "--out-cert", str(cert_path),
    ]
    if meta.get("cap_override") is not None:
        cmd += ["--cap", f"{float(meta['cap_override']):.6f}"]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"bw_cflp_prism failed on {meta['name']} ({mode}): {proc.stderr}\n{proc.stdout}")

    line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
    res = json.loads(line)
    cdata = json.loads(cert_path.read_text(encoding="utf-8"))
    ver = verify_cflp_solution(inst, cdata["open_facilities"], cdata["allocations"], claimed_obj=float(res["obj"]))
    if not ver["valid"]:
        raise RuntimeError(f"VERIFICATION FAILED on {meta['name']} ({mode}): {ver['errors']}")

    obj = float(ver["verified_obj"])
    ref_opt = meta.get("ref_opt")
    lag_lb = float(res.get("lag_lb", 0.0))
    gap_opt_pct = round(100.0 * (obj - ref_opt) / max(1e-9, ref_opt), 6) if ref_opt is not None else None
    gap_lb_pct = round(100.0 * (obj - lag_lb) / max(1e-9, lag_lb), 6) if lag_lb > 0.0 else None

    return {
        "name": meta["name"],
        "suite": meta["suite"],
        "family": meta["family"],
        "m": int(meta["m"]),
        "n": int(meta["n"]),
        "mode": mode,
        "time_limit": float(time_limit),
        "threads": int(threads),
        "seed": int(seed),
        "obj": round(obj, 6),
        "fixed_cost": round(float(ver["fixed_cost"]), 6),
        "transport_cost": round(float(ver["transport_cost"]), 6),
        "ref_opt": ref_opt,
        "lag_lb": round(lag_lb, 6) if lag_lb > 0.0 else None,
        "gap_opt_pct": gap_opt_pct,
        "gap_lb_pct": gap_lb_pct,
        "open_count": int(ver["open_count"]),
        "nnz_alloc": int(ver["nnz_alloc"]),
        "max_dem_err": float(ver["max_dem_err"]),
        "max_cap_viol": float(ver["max_cap_viol"]),
        "drift": float(ver["drift"]),
        "iters": int(res.get("iters", 0)),
        "elapsed": round(float(res.get("elapsed", wall_s)), 5),
        "verified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["all", "ORLIB_CAP", "HOLMBERG", "small", "large"])
    ap.add_argument("--modes", default="greedy_drop,lagrangian_only,tabu_nolag,prism")
    ap.add_argument("--time", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cert-dir", default="certs_ablation")
    ap.add_argument("--exe", default=str(default_exe()))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    if args.suite == "all":
        selected = list(reg.values())
    elif args.suite == "small":
        selected = [m for m in reg.values() if m["family"] != "ORLIB_100x1000"]
    elif args.suite == "large":
        selected = [m for m in reg.values() if m["family"] == "ORLIB_100x1000"]
    else:
        selected = [m for m in reg.values() if m["suite"] == args.suite]

    inst_map: Dict[str, CFLPInstance] = {
        m["name"]: load_instance_from_meta(DATA_DIR, m) for m in selected
    }
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    exe = Path(args.exe)
    cert_root = RESULTS_DIR / args.cert_dir
    cert_root.mkdir(parents=True, exist_ok=True)

    jobs = [(m, mode) for m in selected for mode in modes]
    print(
        f"[cflp] suite={args.suite} n_inst={len(selected)} modes={modes} "
        f"time={args.time}s threads={args.threads} workers={args.workers} total_jobs={len(jobs)}",
        flush=True,
    )
    t0 = time.perf_counter()
    rows: List[Dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                run_one,
                exe,
                m,
                inst_map[m["name"]],
                mode,
                args.time,
                args.threads,
                args.seed,
                cert_root / mode / f"{m['name']}.cflp.json",
            )
            for (m, mode) in jobs
        ]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 40 == 0 or done == len(jobs):
                print(f"  [cflp] {done}/{len(jobs)} verified ({time.perf_counter()-t0:.1f}s)", flush=True)

    rows.sort(key=lambda r: (r["suite"], r["m"], r["n"], r["name"], r["mode"]))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[cflp] Saved {len(rows)} rows to {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
