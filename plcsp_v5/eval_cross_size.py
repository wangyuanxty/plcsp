# -*- coding: utf-8 -*-
"""Zero-shot cross-size generalization evaluation (no retraining).

Loads trained HMAGRA checkpoints (10x6x2 and 10x10x2) and evaluates each
zero-shot on all five test instance families with greedy actions and
n_agv = 3 * n_edge. Uses CPU-friendly execution when CUDA_VISIBLE_DEVICES="".
"""
from __future__ import annotations

import json
import os
import random
import sys
import time

import matplotlib
import matplotlib.cm
if not hasattr(matplotlib.cm, "get_cmap"):
    matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap

import numpy as np
import torch

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "graph-jsp-env", "src"))

# Force deterministic base CLI before importing parameters
sys.argv = [
    sys.argv[0],
    "--encoder_type", "settrans",
    "--machine_intra_attn", "1",
    "--hier", "1",
    "--hier_interval", "8",
    "--hier_alpha", "0.5",
    "--use_agv", "1",
    "--lu_station", "1",
    "--agv_dst_actor", "1",
    "--agv_rule", "0",
    "--agv_top_rule", "0",
    "--top_credit", "team",
]

from parameters import args  # noqa: E402
from algorithm.ppo_algorithm import PPOAlgorithm  # noqa: E402
from instance.generate_allsize_mofjsp_dataset import Instance_Dataset  # noqa: E402
from trainer.train_device import device  # noqa: E402
from trainer.validate import validate_cost_gcn_jointActor_GAT  # noqa: E402
from hierarchy.rules import N_AGV_RULES, N_JOB_RULES, N_MACHINE_RULES  # noqa: E402
from hierarchy.top_ppo import TopLevelController  # noqa: E402

SOURCES = [
    ("10x6", "m3_agv_s1_J10M6", "J10M6E2"),
    ("10x10", "m3_agv_s1_J10M10", "J10M10E2"),
]

TARGETS = [
    ("6x6", 6, 6, 2, 6, "test_Instance_J6M6E2_lu.pkl"),
    ("10x6", 10, 6, 2, 6, "test_Instance_J10M6E2_lu.pkl"),
    ("10x10", 10, 10, 2, 6, "test_Instance_J10M10E2_lu.pkl"),
    ("15x10", 15, 10, 2, 6, "test_Instance_J15M10E2_lu.pkl"),
    ("20x6", 20, 6, 3, 9, "test_Instance_J20M6E3_lu.pkl"),
]


def main() -> int:
    random.seed(args.test_seed)
    np.random.seed(args.test_seed)
    torch.manual_seed(args.test_seed)
    args.eval_seed = 3

    results = {"device": str(device), "matrix": {}}
    datasets = {
        name: Instance_Dataset(
            generate_true=0,
            dataset_pth=os.path.join(REPO, "instance", fname),
        )
        for name, _, _, _, _, fname in TARGETS
    }

    for src_name, run_tag, src_id in SOURCES:
        model_dir = os.path.join(REPO, "trained_model", run_tag)
        results["matrix"][src_name] = {}
        print(f"\n=== Source checkpoint: {src_name} ({run_tag}) ===", flush=True)
        for tgt_name, nj, nm, ne, n_agv, _ in TARGETS:
            t0 = time.time()
            variant = dict(vars(args))
            variant["n_job"] = nj
            variant["n_machine"] = nm
            variant["n_edge"] = ne
            variant["n_agv"] = n_agv
            variant["encoder_type"] = "settrans"
            variant["machine_intra_attn"] = 1
            variant["hier"] = 1
            variant["hier_interval"] = 8
            variant["hier_alpha"] = 0.5
            variant["use_agv"] = 1
            variant["lu_station"] = 1
            variant["agv_dst_actor"] = 1
            variant["agv_rule"] = 0
            variant["agv_rule_name"] = ""
            variant["agv_top_rule"] = 0
            variant["top_credit"] = "team"
            variant["run_tag"] = run_tag

            ppo = PPOAlgorithm(args=variant, load_pretrained=False)
            for name, module in (
                ("job_actor", ppo.job_actor),
                ("machine_actor", ppo.machine_actor_gcn),
                ("agv_actor", ppo.agv_actor),
            ):
                p = os.path.join(model_dir, f"PPO_{name}_{src_id}_top1.pth")
                module.load_state_dict(
                    torch.load(p, map_location=device), strict=False
                )
            top_ctl = TopLevelController(
                input_dim=18,
                head_sizes=(N_JOB_RULES, N_MACHINE_RULES, N_AGV_RULES),
                credit="team",
                device=device,
            )
            top_ctl.load_state_dict(
                torch.load(
                    os.path.join(model_dir, f"PPO_hier_top_{src_id}_top1.pth"),
                    map_location=device,
                )
            )

            data = datasets[tgt_name]
            objs, cost4 = [], []
            for i in range(100):
                _, cost, obj = validate_cost_gcn_jointActor_GAT(
                    ppo=ppo, gantt_flag=False, data=data, data_index=i,
                    data_type="random", greedy=True, args=variant,
                    top_ctl=top_ctl,
                )
                objs.append(float(obj))
                cost4.append([float(x) for x in cost])
            arr = np.asarray(objs, dtype=float)
            c4 = np.asarray(cost4, dtype=float).mean(axis=0).tolist()
            elapsed = time.time() - t0
            results["matrix"][src_name][tgt_name] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=0)),
                "cost4_mean": c4,
                "objs": arr.tolist(),
                "elapsed_s": float(elapsed),
                "n_agv": n_agv,
            }
            print(
                f"  -> {tgt_name:6s} (n_agv={n_agv}): mean={arr.mean():.2f} "
                f"std={arr.std(ddof=0):.2f} ({elapsed:.1f}s)",
                flush=True,
            )

    out_path = os.path.join(REPO, "results", "cross_size_zeroshot.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
