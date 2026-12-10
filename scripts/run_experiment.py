"""Run the paper's comparison on one or more pharmacies.

    python scripts/run_experiment.py data/synthetic/tight_expensive data/synthetic/loose \
        --methods heuristic prior pto cost_aware budget_aware quantile_shift \
        --seeds 42 123 456 789 1234 --out results/table.csv

Each pharmacy directory holds prescriptions.csv, dispensing.csv, drugs.csv
and pharmacy.json. The budget is W = r * W_nat with W_nat the 90th percentile
of daily prescription value over the training period (r = budget_ratio in
pharmacy.json). The daily panel with the refill prior is cached as
panel_<start>_<end>.pkl in the pharmacy directory and rebuilt when any raw
file is newer.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

from pharmacy_ordering import pipeline, training


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text()) if path else {}
    periods = pipeline.Periods(**cfg.get("periods", {}))
    train = training.TrainConfig(**cfg.get("training", {}))
    return cfg, periods, train


RAW_FILES = ("prescriptions.csv", "dispensing.csv", "drugs.csv", "pharmacy.json")


def build_panel(directory, cfg):
    visits, drugs, pharmacy = pipeline.load_raw(directory)
    start = cfg.get("data", {}).get("start", pharmacy.get("start", "2024-12-24"))
    end = cfg.get("data", {}).get("end", pharmacy.get("end", "2026-04-30"))
    cache = Path(directory) / f"panel_{start}_{end}.pkl"
    raw_mtime = max((Path(directory) / f).stat().st_mtime for f in RAW_FILES)
    if cache.exists() and cache.stat().st_mtime >= raw_mtime:
        panel = pd.read_pickle(cache)
    else:
        panel = pipeline.attach_prior(pipeline.daily_panel(visits, drugs, start, end), visits)
        panel.to_pickle(cache)
    return panel, pharmacy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pharmacies", nargs="+")
    ap.add_argument("--config", default=str(Path(__file__).parents[1] / "configs" / "default.yaml"))
    ap.add_argument("--methods", nargs="+", default=list(pipeline.ALL_METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--max-epochs", type=int, default=None, help="override training.max_epochs")
    ap.add_argument("--out", default="results/table.csv")
    ap.add_argument("--device", default="auto",
                    help="device for the model: auto (CUDA if available, else CPU), cpu, cuda, cuda:1, ...")
    ap.add_argument("--verbose", action="store_true", help="log every training epoch")
    args = ap.parse_args()

    cfg, periods, train_cfg = load_config(args.config)
    if args.max_epochs is not None:
        train_cfg.max_epochs = args.max_epochs
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    t_days = float(cfg.get("t_days", 30.0))
    device = pipeline.resolve_device(args.device)
    print(f"device: {device}")

    rows, histories = [], []
    for directory in args.pharmacies:
        panel, pharmacy = build_panel(directory, cfg)
        W, w_nat = pipeline.budget_from_data(panel, periods, pharmacy["budget_ratio"])
        c_short = float(pharmacy["c_short"])
        print(f"\n{pharmacy['name']}: c_short={c_short:g}  r={pharmacy['budget_ratio']}  "
              f"W={W:,.0f}  W_nat={w_nat:,.0f}")
        for method in args.methods:
            seeds = [None] if method in ("heuristic", "prior") else args.seeds
            for seed in seeds:
                t0 = time.time()
                log = (lambda s: print("      " + s, flush=True)) if args.verbose else None
                res = pipeline.run_method(method, panel, periods, c_short, W, t_days,
                                          seed=seed if seed is not None else 0, cfg=train_cfg, log=log,
                                          device=device)
                res.update(pharmacy=pharmacy["name"], seconds=round(time.time() - t0, 1))
                for h in res.pop("history", []):
                    histories.append({"pharmacy": pharmacy["name"], "method": method, "seed": seed, **h})
                rows.append(res)
                train = (f"  train binding={res['train_binding_rate']:.2f} capped={res['train_capped_rate']:.2f}"
                         f"  best_epoch={res['best_epoch']}" if "best_epoch" in res else "")
                print(f"  {method:15s} seed={seed}  cost={res['cost_M']:.3f}M  "
                      f"stockout={res['stockout_pct']:.2f}%  months={res['months_on_hand']:.2f}  "
                      f"lambda mean={res['mean_lambda']:.3g} median={res['median_lambda']:.3g} "
                      f"p90={res['p90_lambda']:.3g} binding_days={res['binding_days']:.2f}"
                      f"{train}  ({res['seconds']}s)", flush=True)
                out = Path(args.out)
                out.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(out, index=False)
                if histories:
                    pd.DataFrame(histories).to_csv(out.with_name(out.stem + "_history.csv"), index=False)

    df = pd.DataFrame(rows)
    summary = df.groupby(["pharmacy", "method"], sort=False)["cost_M"].agg(["mean", "std", "count"])
    print("\n", summary.round(3).to_string())


if __name__ == "__main__":
    main()
