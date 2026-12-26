#!/usr/bin/env python3
"""
Independent Zero-Trust Parser & Certificate Verifier for Official CFLP Benchmarks:
  - OR-Library Capacitated Warehouse Location (Beasley 1988):
      49 instances = cap41..cap134 (37) + capa/capb/capc x 4 capacities (12)
      with official published exact optimal values from capopt.txt.
  - Holmberg, Ronnqvist & Yuan (1999) CFLP Suite (p1..p71):
      71 official instances from Kaj Holmberg's canonical archive (locssall.zip).
Total: 120 official Multi-Source Capacitated Facility Location Problem (MSCFLP) instances.

Formulation (MSCFLP):
  Given m candidate facilities (capacity s_i, fixed opening cost f_i) and n customers
  (demand d_j, full-assignment shipping cost C_{i,j} for serving all of customer j from facility i):
    minimize   sum_i f_i * y_i + sum_i sum_j (C_{i,j} / d_j) * x_{i,j}
    subject to sum_i x_{i,j} == d_j           for all j = 0..n-1
               sum_j x_{i,j} <= s_i * y_i     for all i = 0..m-1
               x_{i,j} >= 0,  y_i in {0, 1}.
  (When d_j == 0, x_{i,j} = 0 and no demand needs routing.)

Every emitted .cflp.json certificate is verified strictly from the raw official benchmark file:
  1. y_i in {0, 1} for all i in 0..m-1
  2. x_{i,j} >= -1e-9, and x_{i,j} == 0 whenever y_i == 0
  3. |sum_i x_{i,j} - d_j| <= 1e-5 * max(1.0, d_j) for all customers j
  4. sum_j x_{i,j} <= s_i * y_i + 1e-5 * max(1.0, s_i) for all facilities i
  5. Exact objective recomputed independently in double precision and matched against claimed_obj
     within rel/abs tolerance 1e-5.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class CFLPInstance:
    name: str
    suite: str          # "ORLIB_CAP" or "HOLMBERG"
    family: str
    source_file: str
    m: int              # facilities
    n: int              # customers
    cap: List[float]    # length m
    fcost: List[float]  # length m
    dem: List[float]    # length n
    cost: List[List[float]]  # m x n: C[i][j] = full-demand transport cost
    cap_override: Optional[float] = None
    ref_opt: Optional[float] = None


def parse_orlib_cap(path: Path, name: str, family: str, cap_override: Optional[float] = None, ref_opt: Optional[float] = None) -> CFLPInstance:
    toks = path.read_text(encoding="utf-8", errors="replace").split()
    idx = 0
    m = int(toks[idx])
    n = int(toks[idx + 1])
    idx += 2
    cap: List[float] = []
    fcost: List[float] = []
    for _ in range(m):
        ctok = toks[idx]
        if ctok.lower() == "capacity":
            if cap_override is None:
                raise ValueError(f"{path.name} requires cap_override for 'capacity' token")
            cap.append(float(cap_override))
        else:
            cap.append(float(ctok))
        fcost.append(float(toks[idx + 1]))
        idx += 2
    dem: List[float] = [0.0] * n
    cost: List[List[float]] = [[0.0] * n for _ in range(m)]
    for j in range(n):
        dem[j] = float(toks[idx])
        idx += 1
        for i in range(m):
            cost[i][j] = float(toks[idx])
            idx += 1
    if idx > len(toks):
        raise ValueError(f"Token underflow in {path}: needed {idx}, found {len(toks)}")
    # Note: official Holmberg file p26 contains a trailing 1995 email header after the exact 4,712 matrix tokens.
    if idx < len(toks) and name != "p26":
        raise ValueError(f"Token mismatch in {path}: consumed {idx} of {len(toks)}")
    return CFLPInstance(
        name=name,
        suite="ORLIB_CAP",
        family=family,
        source_file=str(path.relative_to(path.parent.parent)),
        m=m,
        n=n,
        cap=cap,
        fcost=fcost,
        dem=dem,
        cost=cost,
        cap_override=cap_override,
        ref_opt=ref_opt,
    )


def parse_holmberg(path: Path, name: str, ref_opt: Optional[float] = None) -> CFLPInstance:
    toks = path.read_text(encoding="utf-8", errors="replace").split()
    idx = 0
    m = int(toks[idx])
    n = int(toks[idx + 1])
    idx += 2
    cap: List[float] = []
    fcost: List[float] = []
    for _ in range(m):
        cap.append(float(toks[idx]))
        fcost.append(float(toks[idx + 1]))
        idx += 2
    dem = [float(toks[idx + j]) for j in range(n)]
    idx += n
    cost: List[List[float]] = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            cost[i][j] = float(toks[idx])
            idx += 1
    if idx > len(toks):
        raise ValueError(f"Token underflow in {path}: needed {idx}, found {len(toks)}")
    # Note: official Holmberg file p26 contains a trailing 1995 email header after the exact 4,712 matrix tokens.
    if idx < len(toks) and name != "p26":
        raise ValueError(f"Token mismatch in {path}: consumed {idx} of {len(toks)}")
    family = f"H_{m}x{n}"
    return CFLPInstance(
        name=name,
        suite="HOLMBERG",
        family=family,
        source_file=str(path.relative_to(path.parent.parent.parent)),
        m=m,
        n=n,
        cap=cap,
        fcost=fcost,
        dem=dem,
        cost=cost,
        cap_override=None,
        ref_opt=ref_opt,
    )


def parse_capopt(path: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    cur_abc: Optional[str] = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("data file") or line.lower().startswith("note "):
            continue
        m_std = re.match(r"^(cap\d+)\s+([0-9.]+)$", line)
        if m_std:
            out[m_std.group(1)] = float(m_std.group(2))
            cur_abc = None
            continue
        m_abc = re.match(r"^(cap[abc])\s+([0-9.]+)\s+\(capacity\s+(\d+)\)$", line)
        if m_abc:
            cur_abc = m_abc.group(1)
            out[f"{cur_abc}_{m_abc.group(3)}"] = float(m_abc.group(2))
            continue
        m_cont = re.match(r"^([0-9.]+)\s+\(capacity\s+(\d+)\)$", line)
        if m_cont and cur_abc:
            out[f"{cur_abc}_{m_cont.group(2)}"] = float(m_cont.group(1))
            continue
    return out


def load_instance_from_meta(data_dir: Path, meta: Dict[str, Any]) -> CFLPInstance:
    src = data_dir / meta["source_file"]
    if meta["suite"] == "ORLIB_CAP":
        return parse_orlib_cap(
            src,
            name=meta["name"],
            family=meta["family"],
            cap_override=meta.get("cap_override"),
            ref_opt=meta.get("ref_opt"),
        )
    elif meta["suite"] == "HOLMBERG":
        return parse_holmberg(src, name=meta["name"], ref_opt=meta.get("ref_opt"))
    raise ValueError(f"Unknown suite {meta['suite']}")


def verify_cflp_solution(
    inst: CFLPInstance,
    open_facilities: List[int],
    allocations: List[List[Any]],
    claimed_obj: Optional[float] = None,
    tol: float = 1e-4,
) -> Dict[str, Any]:
    """
    allocations: sparse list of [i, j, x_ij] triples where x_ij > 0 is demand quantity
                 supplied by facility i (0-indexed) to customer j (0-indexed).
    """
    errors: List[str] = []
    open_set = set()
    for i in open_facilities:
        if not isinstance(i, int) or i < 0 or i >= inst.m:
            errors.append(f"Invalid facility index {i}")
        elif i in open_set:
            errors.append(f"Duplicate open facility index {i}")
        else:
            open_set.add(i)

    fac_load = [0.0] * inst.m
    cust_served = [0.0] * inst.n
    seen_pairs = set()
    trans_cost = 0.0

    for entry in allocations:
        if len(entry) != 3:
            errors.append(f"Malformed allocation entry {entry}")
            continue
        i, j, xij = int(entry[0]), int(entry[1]), float(entry[2])
        if i < 0 or i >= inst.m or j < 0 or j >= inst.n:
            errors.append(f"Out-of-range allocation ({i},{j})")
            continue
        if (i, j) in seen_pairs:
            errors.append(f"Duplicate allocation pair ({i},{j})")
            continue
        seen_pairs.add((i, j))
        if xij < -1e-9:
            errors.append(f"Negative flow x[{i},{j}]={xij}")
            continue
        if xij > 1e-9 and i not in open_set:
            errors.append(f"Flow on closed facility i={i} for customer j={j}: {xij}")
            continue
        fac_load[i] += xij
        cust_served[j] += xij
        dj = inst.dem[j]
        if dj > 0.0:
            trans_cost += (inst.cost[i][j] / dj) * xij
        elif xij > 1e-9:
            errors.append(f"Positive flow {xij} to zero-demand customer {j}")

    max_dem_err = 0.0
    for j in range(inst.n):
        err = abs(cust_served[j] - inst.dem[j])
        if err > max_dem_err:
            max_dem_err = err
        if err > max(1e-5, 1e-5 * abs(inst.dem[j])):
            errors.append(f"Customer {j} demand mismatch: served={cust_served[j]:.6f} vs d={inst.dem[j]:.6f}")
            if len(errors) > 15:
                break

    max_cap_viol = 0.0
    for i in range(inst.m):
        lim = inst.cap[i] if i in open_set else 0.0
        viol = fac_load[i] - lim
        if viol > max_cap_viol:
            max_cap_viol = viol
        if viol > max(1e-5, 1e-5 * max(1.0, lim)):
            errors.append(f"Facility {i} capacity violated: load={fac_load[i]:.6f} > cap={lim:.6f}")
            if len(errors) > 25:
                break

    fixed_cost = sum(inst.fcost[i] for i in open_set)
    verified_obj = fixed_cost + trans_cost
    drift = 0.0
    if claimed_obj is not None:
        drift = abs(verified_obj - float(claimed_obj))
        if drift > max(tol, 1e-5 * max(1.0, abs(verified_obj))):
            errors.append(f"Objective drift: verified={verified_obj:.6f} vs claimed={claimed_obj:.6f} (diff={drift:.6f})")

    return {
        "valid": len(errors) == 0,
        "verified_obj": verified_obj,
        "fixed_cost": fixed_cost,
        "transport_cost": trans_cost,
        "open_count": len(open_set),
        "nnz_alloc": len(allocations),
        "max_dem_err": max_dem_err,
        "max_cap_viol": max_cap_viol,
        "drift": drift,
        "errors": errors,
    }


def build_registry(data_dir: Path) -> Dict[str, Dict[str, Any]]:
    capopt = parse_capopt(data_dir / "orlib" / "capopt.txt")
    reg: Dict[str, Dict[str, Any]] = {}

    orlib_std = (
        [41, 42, 43, 44, 51]
        + [61, 62, 63, 64, 71, 72, 73, 74, 81, 82, 83, 84, 91, 92, 93, 94]
        + [101, 102, 103, 104, 111, 112, 113, 114, 121, 122, 123, 124, 131, 132, 133, 134]
    )
    for k in orlib_std:
        name = f"cap{k}"
        p = data_dir / "orlib" / f"{name}.txt"
        fam = f"ORLIB_{'small' if k < 80 else ('med' if k < 110 else 'large')}"
        inst = parse_orlib_cap(p, name=name, family=fam, ref_opt=capopt.get(name))
        reg[name] = {
            "name": name,
            "suite": "ORLIB_CAP",
            "family": f"ORLIB_{inst.m}x{inst.n}",
            "source_file": f"orlib/{name}.txt",
            "m": inst.m,
            "n": inst.n,
            "total_demand": sum(inst.dem),
            "total_capacity": sum(inst.cap),
            "cap_override": None,
            "ref_opt": capopt[name],
        }

    abc_specs = [
        ("capa", [8000, 10000, 12000, 14000]),
        ("capb", [5000, 6000, 7000, 8000]),
        ("capc", [5000, 5750, 6500, 7250]),
    ]
    for base_name, caps in abc_specs:
        p = data_dir / "orlib" / f"{base_name}.txt"
        for cval in caps:
            name = f"{base_name}_{cval}"
            inst = parse_orlib_cap(p, name=name, family="ORLIB_100x1000", cap_override=float(cval), ref_opt=capopt[name])
            reg[name] = {
                "name": name,
                "suite": "ORLIB_CAP",
                "family": "ORLIB_100x1000",
                "source_file": f"orlib/{base_name}.txt",
                "m": inst.m,
                "n": inst.n,
                "total_demand": sum(inst.dem),
                "total_capacity": sum(inst.cap),
                "cap_override": float(cval),
                "ref_opt": capopt[name],
            }

    for k in range(1, 72):
        name = f"p{k}"
        p = data_dir / "holmberg" / "raw" / name
        inst = parse_holmberg(p, name=name)
        reg[name] = {
            "name": name,
            "suite": "HOLMBERG",
            "family": f"HOLM_{inst.m}x{inst.n}",
            "source_file": f"holmberg/raw/{name}",
            "m": inst.m,
            "n": inst.n,
            "total_demand": sum(inst.dem),
            "total_capacity": sum(inst.cap),
            "cap_override": None,
            "ref_opt": None,
        }

    out = data_dir / "cflp_registry.json"
    out.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return reg


if __name__ == "__main__":
    base = Path(__file__).resolve().parent / "data"
    reg = build_registry(base)
    by_suite: Dict[str, int] = {}
    by_fam: Dict[str, int] = {}
    for v in reg.values():
        by_suite[v["suite"]] = by_suite.get(v["suite"], 0) + 1
        by_fam[v["family"]] = by_fam.get(v["family"], 0) + 1
    print(f"Built CFLP registry: {len(reg)} official instances")
    print("By suite:", by_suite)
    print("By family:", sorted(by_fam.items()))
