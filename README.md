# BW-CFLP-PRISM

100% pure clean-room native C++20/OpenMP solver (zero external LP/MIP libraries, strictly blind CLI) for the Multi-Source Capacitated Facility Location Problem (MSCFLP) across **all 120 official OR-Library (49) and Holmberg (71) benchmarks**.

## Key Verified Results

- **Official OR-Library (`49` instances up to `100 x 1,000`):** **`46/49` (`93.88%`) exact `capopt.txt` global optima matched** (`37/37` standard `cap41..cap134` at `0.0000%` + `9/12` giant `100x1,000`; mean gap **`0.0063%`**, median **`0.0000%`**).
- **Official Holmberg (`71` instances `p1..p71`):** **`0.3621%`** certified mean optimality gap against built-in valid Lagrangian Dual LB (`20/71` proved `0.0000%` exact optimal).
- **Controlled Equal-Time 4-Arm Ablation (`480` 1T runs):** Sweeps all 3 baselines (`35W-84T-1L p=3.06e-06` vs Greedy-Drop, `28W-89T-3L p=3.15e-04` vs Lagrangian-Only, `53W-66T-1L p=1.72e-10` vs Tabu No-Lag/No-PR).
- **100% Exact Feasibility Certificates:** All `120/120` deep `.cflp.json` certificates persisted in `results/certs_deep/prism/` (`max_dem_err = 0.00e+00`, `max_cap_viol = 0.00e+00`).

![Dashboard](results/bw_cflp_prism_dashboard.png)

## Build & Verify
```bash
g++ -O3 -fopenmp -std=c++20 -Wall -Wextra -Werror bw_cflp_prism.cpp -o bw_cflp_prism
```
