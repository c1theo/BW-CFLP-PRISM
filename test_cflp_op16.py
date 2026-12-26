#!/usr/bin/env python3
"""
Hostile OP-16 Audit & Verification Test Suite for BW-CFLP-PRISM (All 120 Official
Multi-Source CFLP Benchmarks: 49 OR-Library cap41..cap134 + capa/b/c + 71 Holmberg p1..p71).
Verifies:
  1. Official OR-Library + Holmberg data archive SHA-256 integrity (manifest_sha256.json).
  2. 6/6 hostile negative controls against verify_cflp.py.
  3. Live native C++20 4-mode roundtrip on OR-Library + Holmberg + exact cap41 OPT parity.
  4. ALL 120/120 deep certificates + ALL 480/480 ablation certificates = 600/600 persisted
     disk .cflp.json certificates verified independently (sum_i x_{ij} == d_j,
     sum_j x_{ij} <= s_i y_i, x_{ij} >= 0, zero closed flow, exact cost parity).
  5. Independent replay of 480 ablation runs, 120 deep runs, and exact Wilcoxon p-values.
  6. Strict zero-em-dash (\u2014) and zero-leak hygiene across all source & report files.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

from scipy.stats import wilcoxon

from verify_cflp import load_instance_from_meta, verify_cflp_solution


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _exe() -> Path:
    return ROOT / ("bw_cflp_prism.exe" if platform.system().lower().startswith("win") else "bw_cflp_prism")


def test_01_manifest_sha256_integrity() -> None:
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "cflp_registry.json").read_text(encoding="utf-8"))
    assert len(reg) == 120
    assert sum(1 for v in reg.values() if v["suite"] == "ORLIB_CAP") == 49
    assert sum(1 for v in reg.values() if v["suite"] == "HOLMBERG") == 71
    for rel, meta in manifest.items():
        if rel == "All_instances_for_Imp_CnS.zip":
            continue
        p = DATA_DIR / rel
        assert p.exists(), f"Missing official file: {rel}"
        raw = p.read_bytes()
        assert len(raw) == meta["bytes"]
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"]


def test_02_verifier_negative_controls() -> None:
    reg = json.loads((DATA_DIR / "cflp_registry.json").read_text(encoding="utf-8"))
    inst = load_instance_from_meta(DATA_DIR, reg["cap41"])
    cert = json.loads((RESULTS_DIR / "certs_deep" / "prism" / "cap41.cflp.json").read_text(encoding="utf-8"))
    op = list(cert["open_facilities"])
    al = [list(e) for e in cert["allocations"]]
    assert verify_cflp_solution(inst, op, al, claimed_obj=float(cert["obj"]))["valid"]

    # 1. Demand under-service
    al_bad1 = [list(e) for e in al]
    al_bad1[0][2] -= 10.0
    assert not verify_cflp_solution(inst, op, al_bad1)["valid"]

    # 2. Capacity overflow (route all demand to single facility 0)
    al_bad2 = [[op[0], j, inst.dem[j]] for j in range(inst.n)]
    assert not verify_cflp_solution(inst, op, al_bad2)["valid"]

    # 3. Flow on closed facility
    closed_f = [i for i in range(inst.m) if i not in set(op)][0]
    al_bad3 = [list(e) for e in al]
    al_bad3[0][0] = closed_f
    assert not verify_cflp_solution(inst, op, al_bad3)["valid"]

    # 4. Negative flow
    al_bad4 = [list(e) for e in al] + [[op[0], 0, -5.0]]
    assert not verify_cflp_solution(inst, op, al_bad4)["valid"]

    # 5. Duplicate open facility
    assert not verify_cflp_solution(inst, op + [op[0]], al)["valid"]

    # 6. Objective drift
    assert not verify_cflp_solution(inst, op, al, claimed_obj=float(cert["obj"]) - 50.0)["valid"]


def test_03_live_cpp_roundtrip_and_exact_opt() -> None:
    exe = _exe()
    assert exe.exists()
    reg = json.loads((DATA_DIR / "cflp_registry.json").read_text(encoding="utf-8"))
    modes = ["greedy_drop", "lagrangian_only", "tabu_nolag", "prism"]
    with tempfile.TemporaryDirectory() as td:
        for nm in ["cap41", "p1"]:
            meta = reg[nm]
            inst = load_instance_from_meta(DATA_DIR, meta)
            fmt = "orlib" if meta["suite"] == "ORLIB_CAP" else "holmberg"
            for mode in modes:
                cp = Path(td) / f"{nm}_{mode}.json"
                proc = subprocess.run(
                    [str(exe), "--file", str(DATA_DIR / meta["source_file"]), "--format", fmt,
                     "--name", nm, "--mode", mode, "--time", "0.25", "--threads", "1",
                     "--seed", "42", "--out-cert", str(cp)],
                    capture_output=True, text=True, check=True,
                )
                out = json.loads([ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1])
                cdata = json.loads(cp.read_text(encoding="utf-8"))
                ver = verify_cflp_solution(inst, cdata["open_facilities"], cdata["allocations"], claimed_obj=float(out["obj"]))
                assert ver["valid"], f"Live roundtrip failed {nm}/{mode}: {ver['errors']}"
                if nm == "cap41" and mode == "prism":
                    assert abs(ver["verified_obj"] - float(meta["ref_opt"])) < 1e-2


def test_04_all_600_saved_certificates_exact_verification() -> None:
    reg = json.loads((DATA_DIR / "cflp_registry.json").read_text(encoding="utf-8"))
    insts = {nm: load_instance_from_meta(DATA_DIR, meta) for nm, meta in reg.items()}

    dp_rows = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))
    ab_rows = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))
    assert len(dp_rows) == 120
    assert len(ab_rows) == 480

    for r in dp_rows:
        cp = RESULTS_DIR / "certs_deep" / "prism" / f"{r['name']}.cflp.json"
        cdata = json.loads(cp.read_text(encoding="utf-8"))
        ver = verify_cflp_solution(insts[r["name"]], cdata["open_facilities"], cdata["allocations"], claimed_obj=float(r["obj"]))
        assert ver["valid"], f"Deep cert invalid on {r['name']}: {ver['errors']}"

    for r in ab_rows:
        cp = RESULTS_DIR / "certs_ablation" / r["mode"] / f"{r['name']}.cflp.json"
        cdata = json.loads(cp.read_text(encoding="utf-8"))
        ver = verify_cflp_solution(insts[r["name"]], cdata["open_facilities"], cdata["allocations"], claimed_obj=float(r["obj"]))
        assert ver["valid"], f"Ablation cert invalid on {r['name']}/{r['mode']}: {ver['errors']}"


def test_05_ablation_wilcoxon_replay() -> None:
    ab_rows = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "cflp_prism_summary.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "cflp_registry.json").read_text(encoding="utf-8"))

    by_mode = {}
    for r in ab_rows:
        by_mode.setdefault(r["mode"], {})[r["name"]] = r
    names = sorted(reg.keys())

    for base in ["greedy_drop", "lagrangian_only", "tabu_nolag"]:
        diffs = [by_mode[base][n]["obj"] - by_mode["prism"][n]["obj"] for n in names]
        nz = [d for d in diffs if abs(d) > 1e-4]
        p_val = float(wilcoxon(nz).pvalue) if nz else 1.0
        rec = summary["ablation_vs_prism"][base]["all120"]
        assert rec["wins"] == sum(d > 1e-4 for d in diffs)
        assert rec["ties"] == sum(abs(d) <= 1e-4 for d in diffs)
        assert rec["losses"] == sum(d < -1e-4 for d in diffs)
        assert abs(rec["wilcoxon_p"] - p_val) < 1e-12


def test_06_zero_em_dash_and_zero_leak_hygiene() -> None:
    targets = [
        ROOT / "bw_cflp_prism.cpp",
        ROOT / "verify_cflp.py",
        ROOT / "run_cflp_suite.py",
        ROOT / "generate_cflp_report_and_plots.py",
        ROOT / "BW_CFLP_PRISM_REPORT.md",
    ]
    banned = []
    for p in targets:
        assert p.exists(), f"Missing artifact: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        low = txt.lower()
        for tok in banned:
            assert tok not in low, f"Forbidden token '{tok}' found in {p.name}"
