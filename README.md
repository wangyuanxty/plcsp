# H-ST-GRPO

Code and curated benchmark results for *Hierarchical multi-agent group-relative advantage learning for multi-workshop flexible job shop scheduling with automated guided vehicle transport*.
The controller pairs dual Set Transformer encoders and hierarchical PPO/GRPO (no value critic) across operation, machine, and AGV decisions.

## Structure

- `plcsp_v5/` — Environment, hierarchical GRPO training (`Run.py`), evaluation (`eval_st_seed3.py`, `eval_cross_size.py`), baselines (`baselines/`), and unit tests (`tests/`).
- `plcsp_v5/results/` — Curated benchmark JSONs (PDR, RGA, weight sweeps, cross-size transfer, dynamic repair, and statistical tests).

## Quick Start

Install the vendored environment package from the repository root:

```bash
pip install -e plcsp_v5/graph-jsp-env --no-deps
```

Run training and evaluation from `plcsp_v5/` (6×6×2 example):

```bash
cd plcsp_v5
python Run.py --n_job 6 --n_machine 6 --n_edge 2 --lu_station 1 \
  --encoder_type settrans --machine_intra_attn 1 \
  --hier 1 --hier_interval 8 --hier_alpha 0.5 --top_credit team \
  --use_agv 1 --n_agv 6 --cross_delay 5 --cross_leg_ratio 0.5 \
  --agv_dst_actor 1 --agv_rule 0 --agv_top_rule 0 \
  --st_token_context 1 --st_task_features 1 --st_edge_features 0 \
  --algo grpo --episode_num 200 --buffer_size 8 --resample_freq 8 \
  --LR 1e-3 --use_lr_decay 0 --eval_sample 100 \
  --random_weight_type eval --seed 1 --train_seed 1 --run_tag demo

python eval_st_seed3.py --n_job 6 --n_machine 6 --n_edge 2 --lu_station 1 \
  --encoder_type settrans --machine_intra_attn 1 \
  --hier 1 --hier_interval 8 --hier_alpha 0.5 --top_credit team \
  --use_agv 1 --n_agv 6 --cross_delay 5 --cross_leg_ratio 0.5 \
  --agv_dst_actor 1 --agv_rule 0 --agv_top_rule 0 --run_tag demo
```

Baselines and tests:

```bash
python baselines/agv_baselines.py --instances instance/test_Instance_J6M6E2_lu.pkl --mode pdr --agv 1 --out results/demo_pdr.json
python baselines/agv_baselines.py --instances instance/test_Instance_J6M6E2_lu.pkl --mode rga --seeds 3 --out results/demo_rga.json
pytest tests/
```

## Attribution & License

Built upon `E2E-MAPPO-for-MT-FJSP` and `graph-jsp-env` under the MIT License; see `plcsp_v5/NOTICE.md` and `plcsp_v5/LICENSE`.
