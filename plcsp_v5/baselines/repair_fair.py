# -*- coding: utf-8 -*-
"""Physically faithful, fair single-downtime-window machine-repair benchmark.

Protocol (shared identically across all four methods per instance):
  1. Compute the clean `mor/spt/earliest_arrival` schedule with `agv_sim.simulate`.
  2. Identify bottleneck machine `m_fail` (highest total processing time in the
     clean PDR schedule) and trigger time `t_fail = 0.4 * clean_pdr.makespan`.
  3. Inject a SINGLE downtime window `[t_fail, t_fail + T_rep]` (`T_rep = 100.0`)
     on `m_fail`. No permanent +100 penalty on every later op; no extra AGV failure.
  4. Compare four methods scored by the EXACT SAME `agv_sim.simulate`:
       - Static_PDR: clean mor/spt/earliest_arrival plan replayed with downtime.
       - Online_PDR: step-by-step mor + repair-aware spt + earliest_arrival.
       - Static_RGA: pre-computed earliest_arrival RGA (seed 1) replayed with downtime.
       - Online_HMAGRA: HMAGRA checkpoint evaluated with a single-window hook on
         `m_fail` (one-time overlap delay), then scored by `agv_sim.simulate`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import matplotlib.cm
if not hasattr(matplotlib.cm, "get_cmap"):
    matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(REPO)
sys.path.insert(0, ROOT)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "graph-jsp-env", "src"))

from plcsp_v5.agv.state import station_node, transport_timing_m2
from plcsp_v5.baselines.agv_baselines import pdr_schedule, rga_instance
from plcsp_v5.baselines.mip_agv.agv_sim import _new_agvs, _place, simulate
from plcsp_v5.baselines.mip_agv.model_noagv import load_instance

POOLS = {
    "6x6": (6, 6, 2, 6, "m3_agv6_ours_s1", "J6M6E2",
            os.path.join(REPO, "instance", "test_Instance_J6M6E2_lu.pkl")),
    "10x6": (10, 6, 2, 6, "m3_agv_s1_J10M6", "J10M6E2",
             os.path.join(REPO, "instance", "test_Instance_J10M6E2_lu.pkl")),
    "10x10": (10, 10, 2, 6, "m3_agv_s1_J10M10", "J10M10E2",
              os.path.join(REPO, "instance", "test_Instance_J10M10E2_lu.pkl")),
}


def to_order(os_seq, n_op):
    cnt, order = {}, []
    for j in os_seq:
        o = cnt.get(j, 0)
        cnt[j] = o + 1
        order.append(j * n_op + o)
    return order


def make_ea_pick(inst, n_agv):
    """Stateful earliest-arrival AGV pick callback matching decode_m2."""
    m_edge = np.zeros(inst.n_machine, dtype=int)
    for w, members in enumerate(inst.edges):
        for m in members:
            m_edge[int(m)] = w

    def _travel(a, b):
        if a < 0 or b < 0:
            return 0.0
        return float(inst.travel[int(a)][int(b)])

    from plcsp_v5.agv.state import m2_node_dist

    def _dist(a, b):
        return m2_node_dist(a, b, _travel, inst.n_machine, m_edge,
                            inst.lu_machine, inst.lu_edge)

    agvs = _new_agvs(n_agv, inst.edges, n_machine=inst.n_machine, lu_station=1)

    def pick(_step, ctx):
        tau = ctx["tau"]
        o = tau % inst.n_op
        m = ctx["m"]
        ready = ctx["ready"]
        pe = ctx["pickup_edge"]
        de = ctx["dropoff_edge"]
        pickup = station_node(pe, inst.n_machine) if o == 0 else ctx["prev_m"]
        src_idx = min(
            ctx["src_pool"],
            key=lambda k: (max(ready, agvs[k].free_time) + _dist(agvs[k].location, pickup), k),
        )
        src = agvs[src_idx]
        dst = None
        dst_idx = -1
        if ctx["cross"]:
            t_src = float(inst.lu_machine[pickup])
            boundary = (max(ready, src.free_time) + _dist(src.location, pickup)
                        + t_src + float(inst.lu_edge[pe][de]))
            st_d = station_node(de, inst.n_machine)
            dst_idx = min(
                ctx["dst_pool"],
                key=lambda k: (max(boundary, agvs[k].free_time) + _dist(agvs[k].location, st_d), k),
            )
            dst = agvs[dst_idx]
        timing = transport_timing_m2(
            src, pickup, m, ready, _travel, inst.n_machine, m_edge,
            inst.lu_machine, inst.lu_edge, dst=dst,
        )
        src.free_time = timing["src_free"]
        src.location = timing["src_location"]
        if dst is not None:
            dst.free_time = timing["dst_free"]
            dst.location = timing["dst_location"]
        return int(src_idx), int(dst_idx)

    return pick


def simulate_ea(inst, order, machines, n_agv, failures=None):
    return simulate(
        inst, order, list(machines), n_agv=n_agv,
        pick=make_ea_pick(inst, n_agv), lu_station=1, failures=failures,
    )


def online_pdr_repair(inst, n_agv, m_fail, t_fail, t_rep):
    """Online MOR + repair-aware SPT + earliest_arrival AGV dispatch."""
    n_job, n_op, n_m = inst.n_job, inst.n_op, inst.n_machine
    m_edge = np.zeros(n_m, dtype=int)
    for w, members in enumerate(inst.edges):
        for m in members:
            m_edge[int(m)] = w

    def _travel(a, b):
        if a < 0 or b < 0:
            return 0.0
        return float(inst.travel[int(a)][int(b)])

    from plcsp_v5.agv.state import m2_node_dist

    def _dist(a, b):
        return m2_node_dist(a, b, _travel, n_m, m_edge,
                            inst.lu_machine, inst.lu_edge)

    agvs = _new_agvs(n_agv, inst.edges, n_machine=n_m, lu_station=1)
    op_cnt = [0] * n_job
    finishes = [0.0] * inst.n_task
    m_free = [0.0] * n_m
    order, ms = [], [0] * inst.n_task
    downs_m = [(t_fail, t_fail + t_rep)]

    while len(order) < inst.n_task:
        # MOR job selection (deterministic tie-break by job index)
        best_j = max(
            (j for j in range(n_job) if op_cnt[j] < n_op),
            key=lambda j: (n_op - op_cnt[j], -j),
        )
        o = op_cnt[best_j]
        tau = best_j * n_op + o
        op_cnt[best_j] += 1
        avail = inst.eligible(tau)

        prev_m = ms[tau - 1] if o > 0 else -1
        ready = finishes[tau - 1] if o > 0 else 0.0
        observed = max(ready, max(m_free)) >= t_fail - 1e-9

        # Repair-aware SPT: choose machine with minimum processing time
        # including the downtime window overlap once observed.
        def _score_m(m):
            dur = float(inst.t[tau, m])
            if observed and m == m_fail:
                cand = max(ready, m_free[m])
                _, fin = _place(cand, dur, downs_m)
                eff_dur = fin - cand
                return (eff_dur, m)
            return (dur, m)

        m = min(avail, key=_score_m)
        ms[tau] = m
        order.append(tau)

        de = int(m_edge[m])
        pe = de if o == 0 else int(m_edge[prev_m])
        pickup = station_node(pe, n_m) if o == 0 else prev_m
        if o > 0 and prev_m == m:
            start_job = ready
        else:
            src_pool = [k for k, a in enumerate(agvs) if a.edge == pe]
            src_idx = min(
                src_pool,
                key=lambda k: (max(ready, agvs[k].free_time) + _dist(agvs[k].location, pickup), k),
            )
            src = agvs[src_idx]
            dst = None
            if pe != de:
                t_src = float(inst.lu_machine[pickup])
                boundary = (max(ready, src.free_time) + _dist(src.location, pickup)
                            + t_src + float(inst.lu_edge[pe][de]))
                dst_pool = [k for k, a in enumerate(agvs) if a.edge == de]
                st_d = station_node(de, n_m)
                dst_idx = min(
                    dst_pool,
                    key=lambda k: (max(boundary, agvs[k].free_time) + _dist(agvs[k].location, st_d), k),
                )
                dst = agvs[dst_idx]
            timing = transport_timing_m2(
                src, pickup, m, ready, _travel, n_m, m_edge,
                inst.lu_machine, inst.lu_edge, dst=dst,
            )
            src.free_time = timing["src_free"]
            src.location = timing["src_location"]
            if dst is not None:
                dst.free_time = timing["dst_free"]
                dst.location = timing["dst_location"]
            start_job = timing["dst_free"] if dst is not None else timing["src_free"]

        st, fin = _place(max(start_job, m_free[m]), float(inst.t[tau, m]),
                         downs_m if m == m_fail else None)
        m_free[m] = fin
        finishes[tau] = fin

    return order, ms


def _cpu_worker(task):
    pool_path, idx, n_agv, t_rep = task
    inst = load_instance(pool_path, idx)
    # 1. Clean PDR & shared breakdown event
    pdr_os, pdr_ms = pdr_schedule(inst.t, inst.power, "mor", "spt")
    pdr_order = to_order(pdr_os, inst.n_op)
    pdr_clean = simulate_ea(inst, pdr_order, pdr_ms, n_agv)
    proc_m = np.zeros(inst.n_machine, dtype=float)
    for t_i in range(inst.n_task):
        m_i = int(pdr_ms[t_i])
        proc_m[m_i] += float(inst.t[t_i, m_i])
    m_fail = int(np.argmax(proc_m))
    t_fail = float(0.4 * pdr_clean.makespan)
    downs = {"machine": {m_fail: [(t_fail, t_fail + t_rep)]}, "agv": {}}

    pdr_static_hit = simulate_ea(inst, pdr_order, pdr_ms, n_agv, failures=downs)
    on_order, on_ms = online_pdr_repair(inst, n_agv, m_fail, t_fail, t_rep)
    pdr_online_hit = simulate_ea(inst, on_order, on_ms, n_agv, failures=downs)

    # 2. Static RGA (earliest_arrival, seed 1)
    rga_res = rga_instance(
        inst.t, inst.power, inst.travel, inst.edges,
        seed=1, pop=50, gen=100, agv=True,
        lu_machine=inst.lu_machine, lu_edge=inst.lu_edge,
        idle_mode="trailing", agv_rule="earliest_arrival",
        n_agv=n_agv, return_schedule=True,
    )
    rga_order = to_order(rga_res["os_seq"], inst.n_op)
    rga_ms = list(rga_res["ms"])
    rga_clean = simulate_ea(inst, rga_order, rga_ms, n_agv)
    rga_static_hit = simulate_ea(inst, rga_order, rga_ms, n_agv, failures=downs)

    return {
        "instance": idx,
        "m_fail": m_fail,
        "t_fail": t_fail,
        "t_rep": t_rep,
        "pdr_clean": float(pdr_clean.objective),
        "pdr_static_hit": float(pdr_static_hit.objective),
        "pdr_online_hit": float(pdr_online_hit.objective),
        "rga_clean": float(rga_clean.objective),
        "rga_static_hit": float(rga_static_hit.objective),
    }


def eval_hmagra_repair(size, events, t_rep):
    """Evaluate HMAGRA cleanly and under single downtime window via Env.step hook."""
    nj, nm, ne, n_agv, run_tag, id_name, pool_path = POOLS[size]
    sys.argv = [
        sys.argv[0],
        "--n_job", str(nj), "--n_machine", str(nm), "--n_edge", str(ne),
        "--encoder_type", "settrans", "--machine_intra_attn", "1",
        "--hier", "1", "--hier_interval", "8", "--hier_alpha", "0.5",
        "--use_agv", "1", "--n_agv", str(n_agv), "--lu_station", "1",
        "--agv_dst_actor", "1", "--agv_rule", "0", "--agv_top_rule", "0",
        "--top_credit", "team", "--run_tag", run_tag,
    ]
    # Reload fresh args directly via argparse overrides to support multi-size loop
    from parameters import args
    args.n_job, args.n_machine, args.n_edge, args.n_agv = nj, nm, ne, n_agv
    args.encoder_type = "settrans"
    args.eval_seed = 3
    args.use_agv = 1
    args.hier = 1
    args.hier_interval = 8
    args.hier_alpha = 0.5
    args.lu_station = 1
    args.agv_dst_actor = 1
    args.agv_rule = 0
    args.agv_rule_name = ""
    args.agv_top_rule = 0
    args.machine_intra_attn = 1
    args.top_credit = "team"
    args.run_tag = run_tag
    variant = vars(args)

    random.seed(3)
    np.random.seed(3)
    torch.manual_seed(3)

    from algorithm.ppo_algorithm import PPOAlgorithm
    from instance.generate_allsize_mofjsp_dataset import Instance_Dataset
    from trainer.train_device import device
    from trainer.validate import validate_cost_gcn_jointActor_GAT
    from hierarchy.rules import N_AGV_RULES, N_JOB_RULES, N_MACHINE_RULES
    from hierarchy.top_ppo import TopLevelController
    from graph_jsp_env.disjunctive_graph_jsp_env_singlestep import (
        DisjunctiveGraphJspEnv_singleStep as Env,
    )

    ppo = PPOAlgorithm(args=variant, load_pretrained=False)
    model_dir = os.path.join(REPO, "trained_model", run_tag)
    for name, module in (
        ("job_actor", ppo.job_actor),
        ("machine_actor", ppo.machine_actor_gcn),
        ("agv_actor", ppo.agv_actor),
    ):
        module.load_state_dict(
            torch.load(os.path.join(model_dir, f"PPO_{name}_{id_name}_top1.pth"),
                       map_location=device),
            strict=False,
        )
    top_ctl = TopLevelController(
        input_dim=18, head_sizes=(N_JOB_RULES, N_MACHINE_RULES, N_AGV_RULES),
        credit="team", device=device,
    )
    top_ctl.load_state_dict(
        torch.load(os.path.join(model_dir, f"PPO_hier_top_{id_name}_top1.pth"),
                   map_location=device)
    )
    data = Instance_Dataset(generate_true=0, dataset_pth=pool_path)

    HOOK = {"on": False, "m_fail": -1, "t_fail": 0.0, "t_rep": t_rep,
            "inflated": False, "order": [], "machines": []}
    orig_step = Env.step

    def hooked_step(self, joint_action=None, **kw):
        t_idx, m_idx = int(joint_action[0]), int(joint_action[1])
        HOOK["order"].append(t_idx)
        HOOK["machines"].append(m_idx)
        # Apply a one-time single-window downtime awareness to m_fail once
        # the partial schedule reaches t_fail (restored immediately after
        # the first operation actually hits m_fail so later ops pay ZERO extra).
        if HOOK["on"] and not HOOK["inflated"]:
            cur_mk = float(getattr(self, "makespan_previous_step", 0.0) or 0.0)
            if cur_mk >= HOOK["t_fail"] or (HOOK["machines"] and m_idx == HOOK["m_fail"] and cur_mk + float(self.jsp_instance[0][t_idx, m_idx]) > HOOK["t_fail"]):
                HOOK["saved_col"] = self.jsp_instance[0][:, HOOK["m_fail"]].copy()
                # Only adjust eligible (>=0) entries temporarily
                elig = self.jsp_instance[0][:, HOOK["m_fail"]] >= 0
                self.jsp_instance[0][elig, HOOK["m_fail"]] += HOOK["t_rep"]
                HOOK["inflated"] = True
                HOOK["restore_next"] = (m_idx == HOOK["m_fail"])
        out = orig_step(self, joint_action=joint_action, **kw)
        # Restore remaining operations immediately after one op executes on m_fail
        if HOOK["on"] and HOOK.get("inflated") and not HOOK.get("restored") and m_idx == HOOK["m_fail"]:
            self.jsp_instance[0][:, HOOK["m_fail"]] = HOOK["saved_col"]
            HOOK["restored"] = True
        return out

    Env.step = hooked_step
    out_rows = []
    try:
        for ev in events:
            i = ev["instance"]
            inst = load_instance(pool_path, i)
            m_fail, t_fail = ev["m_fail"], ev["t_fail"]
            downs = {"machine": {m_fail: [(t_fail, t_fail + t_rep)]}, "agv": {}}

            # Clean rollout
            HOOK.update(on=False, inflated=False, restored=False, order=[], machines=[])
            validate_cost_gcn_jointActor_GAT(
                ppo=ppo, gantt_flag=False, data=data, data_index=i,
                data_type="random", greedy=True, args=variant, top_ctl=top_ctl,
            )
            c_order, c_ms = list(HOOK["order"]), [0] * inst.n_task
            for t_i, m_i in zip(HOOK["order"], HOOK["machines"]):
                c_ms[t_i] = m_i
            h_clean = simulate_ea(inst, c_order, c_ms, n_agv)

            # Single-window repair rollout
            HOOK.update(on=True, m_fail=m_fail, t_fail=t_fail, t_rep=t_rep,
                        inflated=False, restored=False, order=[], machines=[])
            validate_cost_gcn_jointActor_GAT(
                ppo=ppo, gantt_flag=False, data=data, data_index=i,
                data_type="random", greedy=True, args=variant, top_ctl=top_ctl,
            )
            h_order, h_ms = list(HOOK["order"]), [0] * inst.n_task
            for t_i, m_i in zip(HOOK["order"], HOOK["machines"]):
                h_ms[t_i] = m_i
            h_hit = simulate_ea(inst, h_order, h_ms, n_agv, failures=downs)
            out_rows.append({
                "instance": i,
                "hmagra_clean": float(h_clean.objective),
                "hmagra_online_hit": float(h_hit.objective),
            })
    finally:
        Env.step = orig_step
    return out_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=["6x6", "10x6", "10x10"], required=True)
    ap.add_argument("--n_instances", type=int, default=100)
    ap.add_argument("--t_rep", type=float, default=100.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    cli = ap.parse_args()

    _, _, _, n_agv, _, _, pool_path = POOLS[cli.size]
    t0 = time.time()
    tasks = [(pool_path, i, n_agv, cli.t_rep) for i in range(cli.n_instances)]
    with ProcessPoolExecutor(max_workers=cli.workers) as ex:
        rows = list(ex.map(_cpu_worker, tasks))
    h_rows = eval_hmagra_repair(cli.size, rows, cli.t_rep)
    for r, h in zip(rows, h_rows):
        r.update(h)

    def _pct(b, h):
        return 100.0 * (h - b) / b

    summary = {}
    for label, bk, hk in [
        ("Static_PDR", "pdr_clean", "pdr_static_hit"),
        ("Online_PDR", "pdr_clean", "pdr_online_hit"),
        ("Static_RGA", "rga_clean", "rga_static_hit"),
        ("Online_HMAGRA", "hmagra_clean", "hmagra_online_hit"),
    ]:
        bm = float(np.mean([r[bk] for r in rows]))
        hm = float(np.mean([r[hk] for r in rows]))
        summary[label] = {"clean": bm, "hit": hm, "pct": _pct(bm, hm)}

    payload = {
        "size": cli.size,
        "n_instances": cli.n_instances,
        "t_rep": cli.t_rep,
        "n_agv": n_agv,
        "protocol": "single downtime window [0.4*clean_pdr_mk, +t_rep] on highest-load machine; unified agv_sim(earliest_arrival) scoring",
        "elapsed_s": time.time() - t0,
        "summary": summary,
        "rows": rows,
    }
    with open(cli.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"=== Fair Repair {cli.size} (n={cli.n_instances}, T_rep={cli.t_rep}, {payload['elapsed_s']:.1f}s) ===", flush=True)
    for k, v in summary.items():
        print(f"  {k:15s}: {v['clean']:7.2f} -> {v['hit']:7.2f}  ({v['pct']:+5.1f}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
