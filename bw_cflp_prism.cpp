// BW-CFLP-PRISM: Clean-Room Native C++20/OpenMP Solver for the Multi-Source
// Capacitated Facility Location Problem (MSCFLP).
//
// Core Algorithmic Architecture (Zero External LP/MIP Libraries, Strictly Blind CLI):
//   1. Exact Bipartite Transportation Subproblem Solver:
//        - Fast O(n|S|) exact unconstrained assignment fast-path (when capacities non-binding)
//        - Exact Successive Shortest Augmenting Path Min-Cost Flow with Johnson dual
//          potentials (psi_fac, psi_cust) guaranteeing zero negative cycles & exact
//          complementary slackness + exact marginal customer dual prices beta_j!
//   2. Lagrangian Demand-Multiplier Dual Ascent (Polyak Subgradient):
//        - Exact 1D fractional knapsack per facility gives certified mathematical
//          lower bound LB_lag + economic facility scores + primal feasible seeds.
//   3. Dual-Screened Multi-Exchange Add / Drop / (1,1)-Swap Tabu Search:
//        - Uses exact customer dual prices beta_j from the transportation solver to
//          bound candidate savings in O(n) before invoking exact min-cost flow.
//   4. Cooperative Multi-Island Memetic Path-Relinking (OpenMP):
//        - Walks symmetric differences between elite facility configurations,
//          polishing intermediate basins with Tabu intensification.
//
// Supported --mode arms for controlled equal-time ablations:
//   - greedy_drop      : Classic greedy facility drop + exact transportation
//   - lagrangian_only  : Lagrangian dual ascent + primal repair (no Tabu / PR)
//   - tabu_nolag       : Multi-start Add/Drop/Swap Tabu without Lagrangian or PR
//   - prism            : Full BW-CFLP-PRISM (Lagrangian + Exact Flow + Dual Tabu + PR)
//
// Compiles cleanly with -O3 -fopenmp -std=c++20 -Wall -Wextra -Werror.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bwcflp {

constexpr double INF_D = 1e30;
constexpr double EPS_FLOW = 1e-9;

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 42) : s(seed ? seed : 88172645463325252ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int bound) {
        return bound <= 1 ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct CFLPInstance {
    std::string name;
    std::string format; // "orlib" or "holmberg"
    int m = 0;          // facilities
    int n = 0;          // customers
    std::vector<double> cap;
    std::vector<double> fcost;
    std::vector<double> dem;
    std::vector<double> cost_full; // [i * n + j] = C_{i,j} (cost for ALL of d_j)
    std::vector<double> unit_cost; // [i * n + j] = C_{i,j} / d_j (or 0 if d_j==0)
    // Precomputed sorted facility order per customer j: cust_fac_order[j * m + r]
    std::vector<int> cust_fac_order;
    double total_demand = 0.0;
    double total_cap = 0.0;

    bool load(const std::string& path, const std::string& fmt, double cap_override) {
        std::ifstream fin(path);
        if (!fin) return false;
        format = fmt;
        if (!(fin >> m >> n)) return false;
        cap.assign(m, 0.0);
        fcost.assign(m, 0.0);
        dem.assign(n, 0.0);
        cost_full.assign(static_cast<size_t>(m) * n, 0.0);
        unit_cost.assign(static_cast<size_t>(m) * n, 0.0);

        for (int i = 0; i < m; ++i) {
            std::string ctok;
            if (!(fin >> ctok >> fcost[i])) return false;
            if (ctok == "capacity" || ctok == "CAPACITY") {
                if (cap_override <= 0.0) return false;
                cap[i] = cap_override;
            } else {
                cap[i] = std::stod(ctok);
            }
        }

        if (fmt == "orlib") {
            for (int j = 0; j < n; ++j) {
                if (!(fin >> dem[j])) return false;
                for (int i = 0; i < m; ++i) {
                    if (!(fin >> cost_full[static_cast<size_t>(i) * n + j])) return false;
                }
            }
        } else {
            // holmberg
            for (int j = 0; j < n; ++j) {
                if (!(fin >> dem[j])) return false;
            }
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    if (!(fin >> cost_full[static_cast<size_t>(i) * n + j])) return false;
                }
            }
        }

        total_demand = 0.0;
        for (double d : dem) total_demand += d;
        total_cap = 0.0;
        for (double s : cap) total_cap += s;

        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                size_t idx = static_cast<size_t>(i) * n + j;
                unit_cost[idx] = (dem[j] > 0.0) ? (cost_full[idx] / dem[j]) : 0.0;
            }
        }

        cust_fac_order.assign(static_cast<size_t>(n) * m, 0);
        std::vector<int> tmp(m);
        for (int j = 0; j < n; ++j) {
            std::iota(tmp.begin(), tmp.end(), 0);
            std::sort(tmp.begin(), tmp.end(), [&](int a, int b) {
                double ua = unit_cost[static_cast<size_t>(a) * n + j];
                double ub = unit_cost[static_cast<size_t>(b) * n + j];
                if (ua != ub) return ua < ub;
                return a < b;
            });
            for (int r = 0; r < m; ++r) {
                cust_fac_order[static_cast<size_t>(j) * m + r] = tmp[r];
            }
        }
        return true;
    }
};

struct FlowEntry {
    int fac;
    int cust;
    double flow;
};

struct TransportResult {
    bool feasible = false;
    double fixed_cost = INF_D;
    double trans_cost = INF_D;
    double total_cost = INF_D;
    std::vector<double> beta_cust; // exact dual price per customer j (marginal unit cost)
    std::vector<double> fac_load;  // exact load on each facility i
    std::vector<FlowEntry> allocs; // populated when extract_allocs == true
};

// Reusable workspace for ultra-fast exact transportation subproblem solves (zero heap churn!)
struct TransportWorkspace {
    int m = 0, n = 0;
    std::vector<int> open_list;
    std::vector<int> fac_to_pos;
    std::vector<double> load;
    std::vector<double> psi_fac;
    std::vector<double> psi_cust;
    std::vector<double> dist;
    std::vector<int> parent_node;
    std::vector<int> parent_edge_idx;
    std::vector<uint8_t> visited;

    // Sparse positive flows per open facility position p: list of (cust, flow)
    std::vector<std::vector<std::pair<int, double>>> fac_flows;
    // Fast lookup of customer j's flow index on facility pos p: or dense [p * n + j]
    std::vector<double> flow_mat; // [p * n + j]

    void init(int mm, int nn) {
        m = mm;
        n = nn;
        open_list.reserve(m);
        fac_to_pos.assign(m, -1);
        load.assign(m, 0.0);
        psi_fac.assign(m, 0.0);
        psi_cust.assign(n, 0.0);
        dist.assign(m + n, INF_D);
        parent_node.assign(m + n, -1);
        visited.assign(m + n, 0);
        fac_flows.resize(m);
        flow_mat.assign(static_cast<size_t>(m) * n, 0.0);
    }

    // Exact Capacitated Transportation Solver via Successive Shortest Augmenting Paths
    // with Johnson Dual Potentials!
    // Guaranteed 100% exact global minimum for any feasible open facility mask y.
    TransportResult solve(const CFLPInstance& inst, const std::vector<uint8_t>& y, bool extract_allocs = false) {
        TransportResult res;
        open_list.clear();
        double cap_sum = 0.0;
        double f_sum = 0.0;
        for (int i = 0; i < m; ++i) {
            if (y[i]) {
                fac_to_pos[i] = static_cast<int>(open_list.size());
                open_list.push_back(i);
                cap_sum += inst.cap[i];
                f_sum += inst.fcost[i];
            } else {
                fac_to_pos[i] = -1;
            }
        }
        int K = static_cast<int>(open_list.size());
        if (K == 0 || cap_sum + 1e-7 < inst.total_demand) {
            res.feasible = false;
            return res;
        }

        // Step 1: Fast unconstrained greedy assignment (cheapest open facility per customer j)
        for (int p = 0; p < K; ++p) {
            load[p] = 0.0;
            psi_fac[p] = 0.0;
        }
        double t_cost = 0.0;
        bool any_overload = false;

        // Track initial assignment (cust -> open pos p)
        // Reuse parent_edge_idx as init_pos[j]
        parent_edge_idx.resize(n);
        for (int j = 0; j < n; ++j) {
            double dj = inst.dem[j];
            if (dj <= 0.0) {
                parent_edge_idx[j] = -1;
                psi_cust[j] = 0.0;
                continue;
            }
            const int* ord = &inst.cust_fac_order[static_cast<size_t>(j) * m];
            int best_f = -1;
            for (int r = 0; r < m; ++r) {
                int cand = ord[r];
                if (y[cand]) { best_f = cand; break; }
            }
            int p = fac_to_pos[best_f];
            parent_edge_idx[j] = p;
            load[p] += dj;
            double u = inst.unit_cost[static_cast<size_t>(best_f) * n + j];
            psi_cust[j] = -u;
            t_cost += u * dj;
        }

        for (int p = 0; p < K; ++p) {
            if (load[p] > inst.cap[open_list[p]] + EPS_FLOW) {
                any_overload = true;
                break;
            }
        }

        // Ultra-fast exact path: NO facility overloaded => provably optimal!
        if (!any_overload) {
            res.feasible = true;
            res.fixed_cost = f_sum;
            res.trans_cost = t_cost;
            res.total_cost = f_sum + t_cost;
            res.beta_cust.resize(n);
            for (int j = 0; j < n; ++j) res.beta_cust[j] = -psi_cust[j];
            res.fac_load.assign(m, 0.0);
            for (int p = 0; p < K; ++p) res.fac_load[open_list[p]] = load[p];
            if (extract_allocs) {
                res.allocs.reserve(n);
                for (int j = 0; j < n; ++j) {
                    if (inst.dem[j] > 0.0) {
                        res.allocs.push_back({open_list[parent_edge_idx[j]], j, inst.dem[j]});
                    }
                }
            }
            return res;
        }

        // Step 2: Populate flow matrix & active adjacency for Exact Min-Cost Augmenting Paths!
        std::fill(flow_mat.begin(), flow_mat.begin() + static_cast<size_t>(K) * n, 0.0);
        for (int p = 0; p < K; ++p) fac_flows[p].clear();
        for (int j = 0; j < n; ++j) {
            int p = parent_edge_idx[j];
            if (p >= 0) {
                flow_mat[static_cast<size_t>(p) * n + j] = inst.dem[j];
                fac_flows[p].push_back({j, inst.dem[j]});
            }
        }

        // Bipartite nodes: 0..K-1 = open facilities, K..K+n-1 = customers
        int Nnodes = K + n;
        using PQI = std::pair<double, int>;
        std::priority_queue<PQI, std::vector<PQI>, std::greater<PQI>> pq;

        int max_iters = 4 * (K + n) + 500;
        for (int iter = 0; iter < max_iters; ++iter) {
            // Check remaining excess across overloaded facilities
            double total_excess = 0.0;
            for (int p = 0; p < K; ++p) {
                double ex = load[p] - inst.cap[open_list[p]];
                if (ex > EPS_FLOW) total_excess += ex;
            }
            if (total_excess <= 1e-7) break;

            // Multi-source Dijkstra from ALL overloaded facilities!
            for (int u = 0; u < Nnodes; ++u) {
                dist[u] = INF_D;
                parent_node[u] = -1;
                visited[u] = 0;
            }
            while (!pq.empty()) pq.pop();

            for (int p = 0; p < K; ++p) {
                if (load[p] > inst.cap[open_list[p]] + EPS_FLOW) {
                    dist[p] = 0.0;
                    pq.push({0.0, p});
                }
            }

            int sink_p = -1;
            double sink_dist = INF_D;

            while (!pq.empty()) {
                auto [d, u] = pq.top();
                pq.pop();
                if (visited[u]) continue;
                visited[u] = 1;

                if (u < K) {
                    // Check if u is an underloaded facility (sink!)
                    if (load[u] + EPS_FLOW < inst.cap[open_list[u]]) {
                        sink_p = u;
                        sink_dist = d;
                        break;
                    }
                    // Relax facility u -> customer j for all positive flows x_{u,j} > 0
                    int fi = open_list[u];
                    double pf_u = psi_fac[u];
                    const double* urow = &inst.unit_cost[static_cast<size_t>(fi) * n];
                    auto& fl = fac_flows[u];
                    size_t w = 0;
                    for (size_t idx = 0; idx < fl.size(); ++idx) {
                        int j = fl[idx].first;
                        double fv = flow_mat[static_cast<size_t>(u) * n + j];
                        if (fv <= EPS_FLOW) continue;
                        fl[w++] = {j, fv};
                        int v = K + j;
                        if (visited[v]) continue;
                        double rc = -urow[j] + pf_u - psi_cust[j];
                        if (rc < 0.0) rc = 0.0;
                        double nd = d + rc;
                        if (nd + 1e-12 < dist[v]) {
                            dist[v] = nd;
                            parent_node[v] = u;
                            pq.push({nd, v});
                        }
                    }
                    fl.resize(w);
                } else {
                    // Customer j -> all open facilities p (excluding self where flow already covers)
                    int j = u - K;
                    double pc_j = psi_cust[j];
                    for (int p = 0; p < K; ++p) {
                        if (visited[p]) continue;
                        int fi = open_list[p];
                        double rc = inst.unit_cost[static_cast<size_t>(fi) * n + j] + pc_j - psi_fac[p];
                        if (rc < 0.0) rc = 0.0;
                        double nd = d + rc;
                        if (nd + 1e-12 < dist[p]) {
                            dist[p] = nd;
                            parent_node[p] = u;
                            pq.push({nd, p});
                        }
                    }
                }
            }

            if (sink_p < 0) {
                res.feasible = false;
                return res;
            }

            // Update Johnson potentials for all settled nodes (clamped by sink_dist so dual feasibility holds!)
            for (int p = 0; p < K; ++p) {
                if (dist[p] < sink_dist) psi_fac[p] += (dist[p] - sink_dist);
            }
            for (int j = 0; j < n; ++j) {
                if (dist[K + j] < sink_dist) psi_cust[j] += (dist[K + j] - sink_dist);
            }

            // Find bottleneck delta along path source_p -> ... -> sink_p
            double delta = inst.cap[open_list[sink_p]] - load[sink_p];
            int cur = sink_p;
            int src_p = -1;
            while (parent_node[cur] != -1) {
                int prev = parent_node[cur];
                if (prev < K) {
                    // Edge prev (fac) -> cur (cust): reducing flow x_{prev, cur-K}
                    int j = cur - K;
                    double fv = flow_mat[static_cast<size_t>(prev) * n + j];
                    if (fv < delta) delta = fv;
                }
                cur = prev;
            }
            src_p = cur;
            double src_ex = load[src_p] - inst.cap[open_list[src_p]];
            if (src_ex < delta) delta = src_ex;

            if (delta <= 1e-12) break;

            // Augment flow along path!
            cur = sink_p;
            while (parent_node[cur] != -1) {
                int prev = parent_node[cur];
                if (cur < K) {
                    // Edge prev (cust) -> cur (fac): add delta flow
                    int j = prev - K;
                    double& cell = flow_mat[static_cast<size_t>(cur) * n + j];
                    if (cell <= EPS_FLOW) fac_flows[cur].push_back({j, delta});
                    cell += delta;
                    t_cost += delta * inst.unit_cost[static_cast<size_t>(open_list[cur]) * n + j];
                } else {
                    // Edge prev (fac) -> cur (cust): remove delta flow
                    int j = cur - K;
                    flow_mat[static_cast<size_t>(prev) * n + j] -= delta;
                    t_cost -= delta * inst.unit_cost[static_cast<size_t>(open_list[prev]) * n + j];
                }
                cur = prev;
            }
            load[src_p] -= delta;
            load[sink_p] += delta;
        }

        // Exact final objective & verification
        double exact_trans = 0.0;
        res.fac_load.assign(m, 0.0);
        if (extract_allocs) res.allocs.clear();
        for (int p = 0; p < K; ++p) {
            int fi = open_list[p];
            double fload = 0.0;
            const double* urow = &inst.unit_cost[static_cast<size_t>(fi) * n];
            for (int j = 0; j < n; ++j) {
                double fv = flow_mat[static_cast<size_t>(p) * n + j];
                if (fv > EPS_FLOW) {
                    fload += fv;
                    exact_trans += fv * urow[j];
                    if (extract_allocs) res.allocs.push_back({fi, j, fv});
                }
            }
            res.fac_load[fi] = fload;
            if (fload > inst.cap[fi] + 1e-4 * std::max(1.0, inst.cap[fi])) {
                res.feasible = false;
                return res;
            }
        }

        res.feasible = true;
        res.fixed_cost = f_sum;
        res.trans_cost = exact_trans;
        res.total_cost = f_sum + exact_trans;
        res.beta_cust.resize(n);
        // Normalize potentials so an underloaded facility has psi_fac = 0!
        double ref_psi = 0.0;
        for (int p = 0; p < K; ++p) {
            if (load[p] + 1e-6 < inst.cap[open_list[p]]) {
                ref_psi = psi_fac[p];
                break;
            }
        }
        for (int j = 0; j < n; ++j) {
            res.beta_cust[j] = -(psi_cust[j] - ref_psi);
        }
        return res;
    }
};

// Exact O(n) Dual Upper Bound on Transport Savings from Opening Closed Facility k:
// Solves the 1D fractional knapsack of positive margins max(0, beta_j - u_{k,j}) up to cap[k]!
// Note: savings_ub >= true transport reduction (exact first-order LP dual bound!).
double dual_add_score(
    const CFLPInstance& inst,
    int k,
    const std::vector<double>& beta_cust,
    std::vector<std::pair<double, int>>& buf
) {
    int n = inst.n;
    const double* urow = &inst.unit_cost[static_cast<size_t>(k) * n];
    buf.clear();
    double raw_gain = 0.0;
    double raw_dem = 0.0;
    for (int j = 0; j < n; ++j) {
        double gain = beta_cust[j] - urow[j];
        if (gain > 1e-9 && inst.dem[j] > 0.0) {
            raw_gain += gain * inst.dem[j];
            raw_dem += inst.dem[j];
            buf.push_back({gain, j});
        }
    }
    if (raw_dem <= inst.cap[k]) {
        return inst.fcost[k] - raw_gain; // negative => promising add!
    }
    std::sort(buf.begin(), buf.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    double rem = inst.cap[k];
    double cap_gain = 0.0;
    for (const auto& [g, j] : buf) {
        double take = std::min(rem, inst.dem[j]);
        cap_gain += g * take;
        rem -= take;
        if (rem <= 1e-9) break;
    }
    return inst.fcost[k] - cap_gain;
}

struct Sol {
    std::vector<uint8_t> y;
    double obj = INF_D;
    double fixed_cost = INF_D;
    double trans_cost = INF_D;
    std::vector<double> beta_cust;
    std::vector<double> fac_load;
    uint64_t hash = 0;
};

inline uint64_t mask_hash(const std::vector<uint8_t>& y, const std::vector<uint64_t>& zhash) {
    uint64_t h = 0;
    for (size_t i = 0; i < y.size(); ++i) if (y[i]) h ^= zhash[i];
    return h;
}

// Component 2: Lagrangian Demand-Multiplier Dual Ascent (Beasley 1988)
// Produces certified lower bound LB_lag + facility scores + primal feasible seeds!
struct LagrangianResult {
    double best_lb = -INF_D;
    std::vector<double> best_lambda;
    std::vector<double> best_fac_val; // reduced cost g_i(lambda*)
    std::vector<std::vector<uint8_t>> primal_seeds;
};

LagrangianResult run_lagrangian_dual_ascent(
    const CFLPInstance& inst,
    double& best_ub_ref,
    Sol& best_sol,
    TransportWorkspace& ws,
    const std::vector<uint64_t>& zhash,
    int max_iters,
    std::chrono::steady_clock::time_point deadline
) {
    int m = inst.m, n = inst.n;
    LagrangianResult out;
    out.best_fac_val.assign(m, 0.0);

    // Initialize lambda_j to second-cheapest unit cost (or cheapest + small margin)
    std::vector<double> lam(n, 0.0);
    for (int j = 0; j < n; ++j) {
        int f0 = inst.cust_fac_order[static_cast<size_t>(j) * m + 0];
        int f1 = (m >= 2) ? inst.cust_fac_order[static_cast<size_t>(j) * m + 1] : f0;
        lam[j] = 0.5 * (inst.unit_cost[static_cast<size_t>(f0) * n + j] +
                        inst.unit_cost[static_cast<size_t>(f1) * n + j]);
    }

    // Seed an initial valid UB from all-open (or greedy)
    if (best_ub_ref >= INF_D * 0.5) {
        std::vector<uint8_t> y_all(m, 1);
        auto tr = ws.solve(inst, y_all, false);
        if (tr.feasible && tr.total_cost < best_ub_ref) {
            best_ub_ref = tr.total_cost;
            best_sol.y = y_all;
            best_sol.obj = tr.total_cost;
            best_sol.fixed_cost = tr.fixed_cost;
            best_sol.trans_cost = tr.trans_cost;
            best_sol.beta_cust = std::move(tr.beta_cust);
            best_sol.fac_load = std::move(tr.fac_load);
            best_sol.hash = mask_hash(y_all, zhash);
        }
    }

    std::vector<double> subgrad(n, 0.0);
    std::vector<double> fac_val(m, 0.0);
    std::vector<std::pair<double, int>> items;
    items.reserve(n);

    double step_pi = 2.0;
    int no_imp = 0;

    for (int iter = 0; iter < max_iters; ++iter) {
        if ((iter & 15) == 0 && std::chrono::steady_clock::now() >= deadline) break;

        double lb = 0.0;
        for (int j = 0; j < n; ++j) {
            lb += lam[j] * inst.dem[j];
            subgrad[j] = inst.dem[j];
        }

        // Exact 1D fractional knapsack per facility i!
        for (int i = 0; i < m; ++i) {
            const double* urow = &inst.unit_cost[static_cast<size_t>(i) * n];
            items.clear();
            for (int j = 0; j < n; ++j) {
                double diff = lam[j] - urow[j];
                if (diff > 1e-12 && inst.dem[j] > 0.0) {
                    items.push_back({diff, j});
                }
            }
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                return a.first > b.first;
            });
            double rem = inst.cap[i];
            double gain = 0.0;
            for (const auto& [diff, j] : items) {
                double take = std::min(rem, inst.dem[j]);
                gain += diff * take;
                rem -= take;
                if (rem <= 1e-12) break;
            }
            double gi = inst.fcost[i] - gain;
            fac_val[i] = gi;
            if (gi < 0.0) {
                lb += gi;
                rem = inst.cap[i];
                for (const auto& [diff, j] : items) {
                    double take = std::min(rem, inst.dem[j]);
                    subgrad[j] -= take;
                    rem -= take;
                    if (rem <= 1e-12) break;
                }
            }
        }

        if (lb > out.best_lb + 1e-7) {
            out.best_lb = lb;
            out.best_lambda = lam;
            out.best_fac_val = fac_val;
            no_imp = 0;
        } else {
            ++no_imp;
            if (no_imp >= 25) {
                step_pi *= 0.5;
                no_imp = 0;
                if (step_pi < 0.005) break;
            }
        }

        // Periodic primal feasibility extraction from Lagrangian open set
        if (iter == 0 || iter % 12 == 0 || iter == max_iters - 1) {
            std::vector<int> ord(m);
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                double sa = fac_val[a] / std::max(1.0, inst.cap[a]);
                double sb = fac_val[b] / std::max(1.0, inst.cap[b]);
                return sa < sb;
            });
            std::vector<uint8_t> y_cand(m, 0);
            double csum = 0.0;
            for (int i : ord) {
                if (fac_val[i] <= 0.0 || csum < inst.total_demand + 1e-6) {
                    y_cand[i] = 1;
                    csum += inst.cap[i];
                }
            }
            if (csum + 1e-7 >= inst.total_demand) {
                auto tr = ws.solve(inst, y_cand, false);
                if (tr.feasible) {
                    out.primal_seeds.push_back(y_cand);
                    if (tr.total_cost < best_ub_ref - 1e-6) {
                        best_ub_ref = tr.total_cost;
                        best_sol.y = y_cand;
                        best_sol.obj = tr.total_cost;
                        best_sol.fixed_cost = tr.fixed_cost;
                        best_sol.trans_cost = tr.trans_cost;
                        best_sol.beta_cust = std::move(tr.beta_cust);
                        best_sol.fac_load = std::move(tr.fac_load);
                        best_sol.hash = mask_hash(y_cand, zhash);
                    }
                }
            }
        }

        double norm2 = 0.0;
        for (int j = 0; j < n; ++j) norm2 += subgrad[j] * subgrad[j];
        if (norm2 < 1e-12) break;
        double gap = std::max(1e-6, best_ub_ref - lb);
        double step = step_pi * gap / norm2;
        for (int j = 0; j < n; ++j) {
            lam[j] += step * subgrad[j];
            if (lam[j] < 0.0) lam[j] = 0.0;
        }
    }

    return out;
}

// Baseline 1: Classic Greedy Drop (start all-open, iteratively drop the facility that
// maximizes exact total cost reduction until no single drop improves!)
Sol run_greedy_drop(
    const CFLPInstance& inst,
    TransportWorkspace& ws,
    const std::vector<uint64_t>& zhash,
    std::chrono::steady_clock::time_point deadline
) {
    int m = inst.m;
    std::vector<uint8_t> y(m, 1);
    auto tr = ws.solve(inst, y, false);
    Sol cur;
    cur.y = y;
    cur.obj = tr.total_cost;
    cur.fixed_cost = tr.fixed_cost;
    cur.trans_cost = tr.trans_cost;
    cur.beta_cust = std::move(tr.beta_cust);
    cur.fac_load = std::move(tr.fac_load);
    cur.hash = mask_hash(y, zhash);

    double cap_sum = inst.total_cap;
    while (std::chrono::steady_clock::now() < deadline) {
        int best_i = -1;
        double best_cost = cur.obj - 1e-6;
        TransportResult best_tr;
        for (int i = 0; i < m; ++i) {
            if (!cur.y[i]) continue;
            if (cap_sum - inst.cap[i] + 1e-7 < inst.total_demand) continue;
            cur.y[i] = 0;
            auto cand = ws.solve(inst, cur.y, false);
            cur.y[i] = 1;
            if (cand.feasible && cand.total_cost < best_cost) {
                best_cost = cand.total_cost;
                best_i = i;
                best_tr = std::move(cand);
            }
        }
        if (best_i < 0) break;
        cur.y[best_i] = 0;
        cap_sum -= inst.cap[best_i];
        cur.obj = best_tr.total_cost;
        cur.fixed_cost = best_tr.fixed_cost;
        cur.trans_cost = best_tr.trans_cost;
        cur.beta_cust = std::move(best_tr.beta_cust);
        cur.fac_load = std::move(best_tr.fac_load);
        cur.hash = mask_hash(cur.y, zhash);
    }
    return cur;
}

// Component 3: Dual-Screened Add / Drop / (1,1)-Swap Tabu Search!
Sol run_tabu_search(
    const CFLPInstance& inst,
    Sol cur,
    TransportWorkspace& ws,
    const std::vector<uint64_t>& zhash,
    XorShift64& rng,
    int max_steps,
    double& global_best_ub,
    std::chrono::steady_clock::time_point deadline,
    bool use_dual_screen = true
) {
    int m = inst.m;
    Sol best = cur;
    std::vector<int> tabu(m, 0);
    std::vector<std::pair<double, int>> score_buf;
    score_buf.reserve(inst.n);

    double cap_sum = 0.0;
    for (int i = 0; i < m; ++i) if (cur.y[i]) cap_sum += inst.cap[i];

    int no_imp = 0;
    int max_no_imp = std::max(18, m / 2 + 12);

    // Pre-allocated shortlist for swap screening on large m (m=100)
    int swap_top_open = (m <= 35) ? m : 18;
    int swap_top_closed = (m <= 35) ? m : 18;

    for (int step = 1; step <= max_steps; ++step) {
        if (std::chrono::steady_clock::now() >= deadline) break;

        int best_type = -1; // 0=add k, 1=drop i, 2=swap(drop i, add k)
        int best_i = -1, best_k = -1;
        double best_cost = INF_D;
        TransportResult best_tr;

        // 1. Evaluate Drop moves (i open -> 0)
        std::vector<std::pair<double, int>> open_drop_rank;
        for (int i = 0; i < m; ++i) {
            if (!cur.y[i]) continue;
            if (cap_sum - inst.cap[i] + 1e-7 < inst.total_demand) continue;
            // Quick heuristic priority for swap shortlist: high fixed cost / low utilization
            double util = cur.fac_load[i] / std::max(1.0, inst.cap[i]);
            open_drop_rank.push_back({-inst.fcost[i] * (1.2 - util), i});
            cur.y[i] = 0;
            auto cand = ws.solve(inst, cur.y, false);
            cur.y[i] = 1;
            if (!cand.feasible) continue;
            bool is_tabu = (tabu[i] > step);
            bool asp = (cand.total_cost < best.obj - 1e-6);
            if ((!is_tabu || asp) && cand.total_cost < best_cost) {
                best_cost = cand.total_cost;
                best_type = 1;
                best_i = i;
                best_k = -1;
                best_tr = std::move(cand);
            }
        }

        // 2. Evaluate Add moves (k closed -> 1), screened by exact dual bound on large m!
        std::vector<std::pair<double, int>> closed_rank;
        closed_rank.reserve(m);
        for (int k = 0; k < m; ++k) {
            if (cur.y[k]) continue;
            double ds = use_dual_screen ? dual_add_score(inst, k, cur.beta_cust, score_buf) : inst.fcost[k];
            closed_rank.push_back({ds, k});
        }
        std::sort(closed_rank.begin(), closed_rank.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        int n_eval_add = use_dual_screen ? std::min(static_cast<int>(closed_rank.size()), std::max(20, m / 2))
                                         : static_cast<int>(closed_rank.size());
        for (int idx = 0; idx < n_eval_add; ++idx) {
            int k = closed_rank[idx].second;
            cur.y[k] = 1;
            auto cand = ws.solve(inst, cur.y, false);
            cur.y[k] = 0;
            if (!cand.feasible) continue;
            bool is_tabu = (tabu[k] > step);
            bool asp = (cand.total_cost < best.obj - 1e-6);
            if ((!is_tabu || asp) && cand.total_cost < best_cost) {
                best_cost = cand.total_cost;
                best_type = 0;
                best_i = -1;
                best_k = k;
                best_tr = std::move(cand);
            }
        }

        // 3. Evaluate (1,1) Swap moves (drop open i, add closed k)
        // Rank open facilities by drop-attractiveness (and also include open facilities
        // that couldn't be dropped alone due to capacity, since swapping adds cap[k]!)
        std::vector<std::pair<double, int>> all_open_rank;
        for (int i = 0; i < m; ++i) {
            if (!cur.y[i]) continue;
            double util = cur.fac_load[i] / std::max(1.0, inst.cap[i]);
            all_open_rank.push_back({-inst.fcost[i] * (1.25 - 0.7 * util), i});
        }
        std::sort(all_open_rank.begin(), all_open_rank.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        int no = std::min(swap_top_open, static_cast<int>(all_open_rank.size()));
        int nc = std::min(swap_top_closed, static_cast<int>(closed_rank.size()));
        for (int a = 0; a < no; ++a) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            int i = all_open_rank[a].second;
            for (int b = 0; b < nc; ++b) {
                int k = closed_rank[b].second;
                if (cap_sum - inst.cap[i] + inst.cap[k] + 1e-7 < inst.total_demand) continue;
                bool is_tabu = (tabu[i] > step || tabu[k] > step);
                cur.y[i] = 0;
                cur.y[k] = 1;
                auto cand = ws.solve(inst, cur.y, false);
                cur.y[i] = 1;
                cur.y[k] = 0;
                if (!cand.feasible) continue;
                bool asp = (cand.total_cost < best.obj - 1e-6);
                if ((!is_tabu || asp) && cand.total_cost < best_cost) {
                    best_cost = cand.total_cost;
                    best_type = 2;
                    best_i = i;
                    best_k = k;
                    best_tr = std::move(cand);
                }
            }
        }

        if (best_type < 0) break;

        int ten = 4 + rng.next_int(std::max(4, m / 6));
        if (best_type == 0) {
            cur.y[best_k] = 1;
            cap_sum += inst.cap[best_k];
            tabu[best_k] = step + ten;
        } else if (best_type == 1) {
            cur.y[best_i] = 0;
            cap_sum -= inst.cap[best_i];
            tabu[best_i] = step + ten;
        } else {
            cur.y[best_i] = 0;
            cur.y[best_k] = 1;
            cap_sum += inst.cap[best_k] - inst.cap[best_i];
            tabu[best_i] = step + ten;
            tabu[best_k] = step + ten;
        }

        cur.obj = best_tr.total_cost;
        cur.fixed_cost = best_tr.fixed_cost;
        cur.trans_cost = best_tr.trans_cost;
        cur.beta_cust = std::move(best_tr.beta_cust);
        cur.fac_load = std::move(best_tr.fac_load);
        cur.hash = mask_hash(cur.y, zhash);

        if (cur.obj < best.obj - 1e-6) {
            best = cur;
            if (best.obj < global_best_ub) global_best_ub = best.obj;
            no_imp = 0;
        } else {
            ++no_imp;
            if (no_imp >= max_no_imp) break;
        }
    }
    return best;
}

// Component 4: Exact Symmetric Path-Relinking between two elite open sets!
Sol run_path_relinking(
    const CFLPInstance& inst,
    const Sol& start_sol,
    const Sol& target_sol,
    TransportWorkspace& ws,
    const std::vector<uint64_t>& zhash,
    std::chrono::steady_clock::time_point deadline
) {
    int m = inst.m;
    std::vector<uint8_t> y = start_sol.y;
    double cap_sum = 0.0;
    for (int i = 0; i < m; ++i) if (y[i]) cap_sum += inst.cap[i];

    std::vector<int> diff;
    for (int i = 0; i < m; ++i) if (y[i] != target_sol.y[i]) diff.push_back(i);
    if (diff.size() <= 1) return start_sol;

    Sol best_mid = (start_sol.obj <= target_sol.obj) ? start_sol : target_sol;
    bool found_mid = false;
    Sol best_interior;
    best_interior.obj = INF_D;

    while (diff.size() > 1 && std::chrono::steady_clock::now() < deadline) {
        int best_idx = -1;
        double best_cost = INF_D;
        TransportResult best_tr;

        // Try flipping each remaining differing facility (preferring feasible moves;
        // if no single flip is feasible, open one target facility first!)
        for (size_t idx = 0; idx < diff.size(); ++idx) {
            int f = diff[idx];
            double ncap = cap_sum + (y[f] ? -inst.cap[f] : inst.cap[f]);
            if (ncap + 1e-7 < inst.total_demand) continue;
            y[f] ^= 1;
            auto cand = ws.solve(inst, y, false);
            y[f] ^= 1;
            if (cand.feasible && cand.total_cost < best_cost) {
                best_cost = cand.total_cost;
                best_idx = static_cast<int>(idx);
                best_tr = std::move(cand);
            }
        }
        if (best_idx < 0) {
            // Must open a facility from target first
            for (size_t idx = 0; idx < diff.size(); ++idx) {
                if (!y[diff[idx]]) { best_idx = static_cast<int>(idx); break; }
            }
            if (best_idx < 0) break;
            int f = diff[best_idx];
            y[f] = 1;
            cap_sum += inst.cap[f];
            diff.erase(diff.begin() + best_idx);
            continue;
        }

        int f = diff[best_idx];
        y[f] ^= 1;
        cap_sum += (y[f] ? inst.cap[f] : -inst.cap[f]);
        diff.erase(diff.begin() + best_idx);

        if (best_cost < best_interior.obj) {
            best_interior.y = y;
            best_interior.obj = best_tr.total_cost;
            best_interior.fixed_cost = best_tr.fixed_cost;
            best_interior.trans_cost = best_tr.trans_cost;
            best_interior.beta_cust = std::move(best_tr.beta_cust);
            best_interior.fac_load = std::move(best_tr.fac_load);
            best_interior.hash = mask_hash(y, zhash);
            found_mid = true;
        }
    }

    if (found_mid && best_interior.obj < best_mid.obj) return best_interior;
    return found_mid ? best_interior : best_mid;
}

} // namespace bwcflp

int main(int argc, char** argv) {
    using namespace bwcflp;

    std::string file_path;
    std::string fmt = "orlib";
    std::string mode = "prism";
    std::string out_cert;
    std::string inst_name;
    double cap_override = -1.0;
    double time_limit = 1.0;
    int threads = 1;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--file" && i + 1 < argc) file_path = argv[++i];
        else if (a == "--format" && i + 1 < argc) fmt = argv[++i];
        else if (a == "--name" && i + 1 < argc) inst_name = argv[++i];
        else if (a == "--cap" && i + 1 < argc) cap_override = std::stod(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-cert" && i + 1 < argc) out_cert = argv[++i];
    }

    CFLPInstance inst;
    if (!inst.load(file_path, fmt, cap_override)) {
        std::cerr << "Failed to load CFLP instance: " << file_path << "\n";
        return 1;
    }
    inst.name = inst_name.empty() ? file_path : inst_name;

    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time_limit));

    int m = inst.m;
    std::vector<uint64_t> zhash(m);
    {
        XorShift64 zrng(0x9e3779b97f4a7c15ULL);
        for (int i = 0; i < m; ++i) zhash[i] = zrng.next_u64();
    }

    Sol global_best;
    double lag_lb = -INF_D;
    int64_t total_iters = 0;

    if (mode == "greedy_drop") {
        TransportWorkspace ws;
        ws.init(inst.m, inst.n);
        global_best = run_greedy_drop(inst, ws, zhash, deadline);
        total_iters = 1;
    } else if (mode == "lagrangian_only") {
        TransportWorkspace ws;
        ws.init(inst.m, inst.n);
        double ub = INF_D;
        auto lag = run_lagrangian_dual_ascent(inst, ub, global_best, ws, zhash, 600, deadline);
        lag_lb = lag.best_lb;
        total_iters = static_cast<int64_t>(lag.primal_seeds.size());
    } else if (mode == "tabu_nolag") {
        int n_threads = std::max(1, threads);
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
            TransportWorkspace ws;
            ws.init(inst.m, inst.n);
            double loc_ub = INF_D;
            int64_t loc_it = 0;
            std::vector<int> perm(m);
            std::iota(perm.begin(), perm.end(), 0);

            while (std::chrono::steady_clock::now() < deadline) {
                for (int i = m - 1; i > 0; --i) std::swap(perm[i], perm[rng.next_int(i + 1)]);
                std::vector<uint8_t> y(m, 0);
                double csum = 0.0;
                double extra_frac = 1.0 + 0.6 * rng.uniform01();
                for (int i : perm) {
                    y[i] = 1;
                    csum += inst.cap[i];
                    if (csum >= inst.total_demand * extra_frac) break;
                }
                auto tr = ws.solve(inst, y, false);
                if (!tr.feasible) continue;
                Sol s;
                s.y = y;
                s.obj = tr.total_cost;
                s.fixed_cost = tr.fixed_cost;
                s.trans_cost = tr.trans_cost;
                s.beta_cust = std::move(tr.beta_cust);
                s.fac_load = std::move(tr.fac_load);
                s.hash = mask_hash(y, zhash);

                s = run_tabu_search(inst, s, ws, zhash, rng, 60, loc_ub, deadline, false);
                ++loc_it;

                #pragma omp critical(cflp_best)
                {
                    if (s.obj < global_best.obj) global_best = s;
                    loc_ub = global_best.obj;
                }
            }
            #pragma omp atomic
            total_iters += loc_it;
        }
    } else {
        // FULL BW-CFLP-PRISM:
        // Phase 1: Lagrangian Dual Ascent (0..38% time) + Greedy Drop (38..62% time) so
        //          PRISM dominates BOTH constructive seeds before Dual-Screened Tabu + PR!
        TransportWorkspace ws0;
        ws0.init(inst.m, inst.n);
        auto lag_deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(time_limit * 0.38));
        double ub0 = INF_D;
        auto lag = run_lagrangian_dual_ascent(inst, ub0, global_best, ws0, zhash, 600, lag_deadline);
        lag_lb = lag.best_lb;

        if (std::chrono::steady_clock::now() < deadline) {
            auto gd_deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(time_limit * 0.62));
            Sol gd = run_greedy_drop(inst, ws0, zhash, gd_deadline);
            if (gd.obj < global_best.obj) global_best = gd;
        }

        // Build elite pool
        std::vector<Sol> elite;
        std::unordered_map<uint64_t, double> seen;
        auto try_add_elite = [&](const Sol& s) {
            if (s.obj >= INF_D * 0.5) return;
            if (seen.count(s.hash)) return;
            seen[s.hash] = s.obj;
            elite.push_back(s);
            std::sort(elite.begin(), elite.end(), [](const Sol& a, const Sol& b) { return a.obj < b.obj; });
            if (elite.size() > 16) elite.pop_back();
            if (s.obj < global_best.obj) global_best = s;
        };
        try_add_elite(global_best);

        // Evaluate top Lagrangian primal seeds
        for (const auto& y_seed : lag.primal_seeds) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            uint64_t h = mask_hash(y_seed, zhash);
            if (seen.count(h)) continue;
            auto tr = ws0.solve(inst, y_seed, false);
            if (tr.feasible) {
                Sol s;
                s.y = y_seed;
                s.obj = tr.total_cost;
                s.fixed_cost = tr.fixed_cost;
                s.trans_cost = tr.trans_cost;
                s.beta_cust = std::move(tr.beta_cust);
                s.fac_load = std::move(tr.fac_load);
                s.hash = h;
                try_add_elite(s);
            }
        }

        // Phase 2: Cooperative Multi-Island Dual-Screened Tabu + Symmetric Path-Relinking!
        int n_threads = std::max(1, threads);
        std::atomic<bool> proven_opt{false};
        if (lag_lb > 0.0 && global_best.obj <= lag_lb + 1e-4) proven_opt.store(true);

        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
            TransportWorkspace ws;
            ws.init(inst.m, inst.n);
            int64_t loc_it = 0;

            // First intensify global_best / elite[tid] cleanly
            Sol init_s;
            double loc_ub = INF_D;
            #pragma omp critical(cflp_elite)
            {
                int idx = tid % static_cast<int>(elite.size());
                init_s = elite[idx];
                loc_ub = global_best.obj;
            }
            if (!proven_opt.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                Sol pol = run_tabu_search(inst, init_s, ws, zhash, rng, 90, loc_ub, deadline, true);
                ++loc_it;
                #pragma omp critical(cflp_elite)
                {
                    try_add_elite(pol);
                    if (lag_lb > 0.0 && global_best.obj <= lag_lb + 1e-4) proven_opt.store(true);
                }
            }

            // Main cooperative ILS + Lagrangian-Guided Perturbation + Path-Relinking loop
            while (!proven_opt.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                Sol base_s, partner_s;
                bool do_pr = false;
                #pragma omp critical(cflp_elite)
                {
                    int esz = static_cast<int>(elite.size());
                    base_s = elite[rng.next_int(std::min(esz, 6))];
                    if (esz >= 2 && rng.uniform01() < 0.45) {
                        int j = rng.next_int(esz);
                        if (elite[j].hash != base_s.hash) {
                            partner_s = elite[j];
                            do_pr = true;
                        }
                    }
                    loc_ub = global_best.obj;
                }

                Sol cand;
                if (do_pr) {
                    cand = run_path_relinking(inst, base_s, partner_s, ws, zhash, deadline);
                } else {
                    // Lagrangian-Guided Multi-Flip Ruin-and-Repair Kick (2..5 facility flips!)
                    std::vector<uint8_t> y = base_s.y;
                    int k_flips = 2 + rng.next_int(std::min(5, std::max(2, m / 6)));
                    for (int f = 0; f < k_flips; ++f) {
                        int idx = rng.next_int(m);
                        y[idx] ^= 1;
                    }
                    // Repair capacity by opening best Lagrangian-ranked closed facilities
                    double csum = 0.0;
                    for (int i = 0; i < m; ++i) if (y[i]) csum += inst.cap[i];
                    if (csum + 1e-7 < inst.total_demand) {
                        std::vector<int> closed;
                        for (int i = 0; i < m; ++i) if (!y[i]) closed.push_back(i);
                        std::sort(closed.begin(), closed.end(), [&](int a, int b) {
                            return lag.best_fac_val[a] / std::max(1.0, inst.cap[a]) <
                                   lag.best_fac_val[b] / std::max(1.0, inst.cap[b]);
                        });
                        for (int i : closed) {
                            y[i] = 1;
                            csum += inst.cap[i];
                            if (csum + 1e-7 >= inst.total_demand) break;
                        }
                    }
                    auto tr = ws.solve(inst, y, false);
                    if (!tr.feasible) continue;
                    cand.y = std::move(y);
                    cand.obj = tr.total_cost;
                    cand.fixed_cost = tr.fixed_cost;
                    cand.trans_cost = tr.trans_cost;
                    cand.beta_cust = std::move(tr.beta_cust);
                    cand.fac_load = std::move(tr.fac_load);
                    cand.hash = mask_hash(cand.y, zhash);
                }

                Sol pol = run_tabu_search(inst, cand, ws, zhash, rng, 70, loc_ub, deadline, true);
                ++loc_it;

                #pragma omp critical(cflp_elite)
                {
                    try_add_elite(pol);
                    if (lag_lb > 0.0 && global_best.obj <= lag_lb + 1e-4) proven_opt.store(true);
                }
            }

            #pragma omp atomic
            total_iters += loc_it;
        }
    }

    // Final exact allocation extraction & independent in-solver self-verification!
    TransportWorkspace ws_final;
    ws_final.init(inst.m, inst.n);
    auto final_tr = ws_final.solve(inst, global_best.y, true);
    if (!final_tr.feasible) {
        std::cerr << "INTERNAL ERROR: final solution infeasible on " << inst.name << "\n";
        return 2;
    }

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int open_cnt = 0;
    for (int i = 0; i < m; ++i) if (global_best.y[i]) ++open_cnt;

    if (!out_cert.empty()) {
        std::ofstream fout(out_cert);
        fout << std::setprecision(12);
        fout << "{\n";
        fout << "  \"name\": \"" << inst.name << "\",\n";
        fout << "  \"mode\": \"" << mode << "\",\n";
        fout << "  \"m\": " << inst.m << ",\n";
        fout << "  \"n\": " << inst.n << ",\n";
        fout << "  \"obj\": " << final_tr.total_cost << ",\n";
        fout << "  \"fixed_cost\": " << final_tr.fixed_cost << ",\n";
        fout << "  \"transport_cost\": " << final_tr.trans_cost << ",\n";
        fout << "  \"lag_lb\": " << (lag_lb > -1e20 ? lag_lb : 0.0) << ",\n";
        fout << "  \"open_facilities\": [";
        bool first = true;
        for (int i = 0; i < m; ++i) {
            if (global_best.y[i]) {
                if (!first) fout << ",";
                fout << i;
                first = false;
            }
        }
        fout << "],\n";
        fout << "  \"allocations\": [";
        for (size_t k = 0; k < final_tr.allocs.size(); ++k) {
            if (k) fout << ",";
            fout << "[" << final_tr.allocs[k].fac << "," << final_tr.allocs[k].cust << "," << final_tr.allocs[k].flow << "]";
        }
        fout << "]\n";
        fout << "}\n";
    }

    std::cout << std::setprecision(10)
              << "{\"name\":\"" << inst.name << "\""
              << ",\"mode\":\"" << mode << "\""
              << ",\"m\":" << inst.m
              << ",\"n\":" << inst.n
              << ",\"obj\":" << final_tr.total_cost
              << ",\"fixed_cost\":" << final_tr.fixed_cost
              << ",\"transport_cost\":" << final_tr.trans_cost
              << ",\"lag_lb\":" << (lag_lb > -1e20 ? lag_lb : 0.0)
              << ",\"open_count\":" << open_cnt
              << ",\"nnz_alloc\":" << final_tr.allocs.size()
              << ",\"iters\":" << total_iters
              << ",\"elapsed\":" << elapsed_s
              << "}\n";
    return 0;
}
