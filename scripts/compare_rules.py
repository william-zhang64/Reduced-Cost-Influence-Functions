#!/usr/bin/env python
"""Compare the rules for the entering direction at incorrect validation points (Iterative Exp.
Directed with each rule, and Unweighted). Writes <out>/<label>_raw.csv (method, seed, regret).

    python scripts/compare_rules.py table1_shortest_path
    python scripts/compare_rules.py table1_shortest_path --alignment --seeds 50
    python scripts/compare_rules.py --table

--alignment also writes <out>/<label>_alignment.csv: the in-sample alignment gamma_j of every
corrupted training point j at the first iteration (linear upstream only),
    gamma_j = (1/m) sum_v sigma_v kappa(z_j, z_v) delta(B_v, k_v)^T d_j,
with d_j the unit vector along minus the corruption of c_j. --table builds tables/rules.tex
(shortest path).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from rcif import PAPER_CONFIGS  # noqa: E402
from rcif.experiment import build_problem, make_model, make_split  # noqa: E402
from rcif.lp import RULES  # noqa: E402
from rcif.methods import fit_rcif_exp_iterative, fit_unweighted  # noqa: E402

NAMES = {"argmin": "Argmin predicted margin", "last": "Last index",
         "true_cost": "Most negative true-cost margin", "argmax": "Argmax predicted margin"}
TABLE_COLUMNS = [("Shortest Path", "table1_shortest_path")]


def alignment(cfg, split, solver, lp_dim, rules):
    """{rule: gamma_j for every corrupted training point} at the unweighted fit on the training set."""
    Ztr, ytr, Zv, yv = split["Z_train"], split["y_train"], split["Z_val"], split["y_val"]
    shift = ytr - split["y_train_clean"]
    cor = np.flatnonzero(np.abs(shift).sum(1) > 0)
    d = -shift[cor] / np.linalg.norm(shift[cor], axis=1, keepdims=True)
    model = make_model(cfg, lp_dim)
    model.fit(Ztr, ytr, warm_start=False)
    infl, preds = model.influence(Ztr, ytr), model.predict(Zv)
    gamma = {r: np.zeros(len(cor)) for r in rules}
    for v in range(len(Zv)):
        sol = solver.solve_with_basis(preds[v])
        if sol is None:
            continue
        kappa, correct = infl.kappa(Zv[v])[cor], sol.same_cone(yv[v])
        for r in rules:
            k = sol.fragile_direction() if correct else sol.entering_direction(yv[v], rule=r)
            if k is not None:
                gamma[r] += (1.0 if correct else -1.0) * kappa * (d @ sol.directions[k])
    return {r: g / len(Zv) for r, g in gamma.items()}


def run(args):
    os.makedirs(args.out, exist_ok=True)
    base = PAPER_CONFIGS[args.config]
    for label, cfg in base.expand():
        solver, lp_dim, theta = build_problem(cfg)
        seeds = range(*args.seed_range) if args.seed_range else range(args.seeds or cfg.n_seeds)
        raw_path = os.path.join(args.out, f"{label}_raw.csv")
        al_path = os.path.join(args.out, f"{label}_alignment.csv")
        prev = pd.read_csv(raw_path) if os.path.exists(raw_path) else pd.DataFrame(columns=["method", "seed", "regret"])
        prev_al = pd.read_csv(al_path) if os.path.exists(al_path) else pd.DataFrame(columns=["rule", "seed", "gamma"])
        do_al = args.alignment and cfg.model == "linear"
        for seed in seeds:
            sp = make_split(cfg, seed, solver, theta)
            data = (sp["Z_train"], sp["y_train"], sp["Z_val"], sp["y_val"])
            have = set(prev[prev.seed == seed].method)
            rows = []
            for name in ["Unweighted"] + args.rules:
                if name in have:
                    continue
                if name == "Unweighted":
                    model = fit_unweighted(make_model(cfg, lp_dim), solver, *data)
                else:
                    model = fit_rcif_exp_iterative(make_model(cfg, lp_dim), solver, *data, rule=name)
                rows.append(dict(method=name, seed=seed,
                                 regret=solver.mean_regret(model.predict(sp["Z_test"]), sp["y_test"])))
            if rows:
                prev = pd.concat([prev, pd.DataFrame(rows)], ignore_index=True)
                prev.to_csv(raw_path, index=False)
            if do_al and seed not in set(prev_al.seed):
                g = alignment(cfg, sp, solver, lp_dim, args.rules)
                new = pd.DataFrame([dict(rule=r, seed=seed, gamma=x) for r, v in g.items() for x in v])
                prev_al = pd.concat([prev_al, new], ignore_index=True)
                prev_al.to_csv(al_path, index=False)
            if not args.quiet:
                print(f"{label} seed {seed} done", flush=True)
        report(label, prev, prev_al if do_al else None)


def report(label, df, al=None):
    p = df.pivot(index="seed", columns="method", values="regret").astype(float)
    print(f"\n### {label} ({len(p)} seeds; p: paired Wilcoxon against argmax)")
    for m in [r for r in RULES if r in p] + ["Unweighted"]:
        x = p[m].dropna()
        line = f"  {m:<11s} {x.mean():.4f} ± {1.96 * x.std() / np.sqrt(len(x)):.4f}  (n = {len(x)})"
        both = p[[m, "argmax"]].dropna() if m != "argmax" and "argmax" in p else []
        if len(both) >= 10:
            line += f"  p = {wilcoxon(both[m], both['argmax']).pvalue:.4f}"
        if al is not None and len(al) and m in set(al.rule):
            g = al[al.rule == m].gamma.astype(float)
            line += f"  gamma mean {g.mean():.3f}, positive {100 * (g > 0).mean():.0f}%"
        print(line)


def table(args):
    cols, al = {}, None
    for name, label in TABLE_COLUMNS:
        f = os.path.join(args.out, f"{label}_raw.csv")
        if os.path.exists(f):
            cols[name] = pd.read_csv(f).pivot(index="seed", columns="method", values="regret")
    f = os.path.join(args.out, "table1_shortest_path_alignment.csv")
    if os.path.exists(f):
        al = pd.read_csv(f)

    def cell(name, m):
        if name not in cols or m not in cols[name] or cols[name][m].notna().sum() == 0:
            return "--"
        x = cols[name][m].dropna()
        return f"{x.mean():.4f} $\\pm$ {1.96 * x.std() / np.sqrt(len(x)):.4f}"

    def gam(m):
        if al is None or m not in set(al.rule):
            return "-- & --"
        g = al[al.rule == m].gamma
        return f"{g.mean():.3f} & {100 * (g > 0).mean():.0f}\\%"

    names = [n for n, _ in TABLE_COLUMNS]
    tex = ["\\begin{tabular}{l" + "c" * (len(names) + 2) + "}", "\\toprule",
           "Rule at incorrect points & " + " & ".join(names) + " & $\\gamma$ mean & $\\gamma > 0$ \\\\", "\\midrule"]
    for r in ["argmin", "last", "true_cost", "argmax"]:
        tex.append(f"{NAMES[r]} & " + " & ".join(cell(n, r) for n in names) + f" & {gam(r)} \\\\")
    tex += ["\\midrule", "Unweighted & " + " & ".join(cell(n, "Unweighted") for n in names) + " & & \\\\",
            "\\bottomrule", "\\end{tabular}"]
    os.makedirs(args.tables, exist_ok=True)
    with open(os.path.join(args.tables, "rules.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex) + "\n")
    print("\n".join(tex))
    for name, label in TABLE_COLUMNS:
        if name in cols:
            report(label, pd.read_csv(os.path.join(args.out, f"{label}_raw.csv")),
                   al if label == "table1_shortest_path" else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", nargs="?", choices=sorted(PAPER_CONFIGS))
    p.add_argument("--out", default=os.path.join("results", "rules"))
    p.add_argument("--tables", default="tables")
    p.add_argument("--rules", nargs="+", default=list(RULES), choices=RULES)
    p.add_argument("--seeds", type=int, default=None, help="number of seeds (default: config)")
    p.add_argument("--seed-range", type=int, nargs=2, metavar=("START", "STOP"))
    p.add_argument("--alignment", action="store_true", help="also measure the in-sample alignment gamma")
    p.add_argument("--table", action="store_true", help="build tables/rules.tex from the saved results")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    if args.table:
        return table(args)
    if args.config is None:
        p.error("give a config, or --table")
    run(args)


if __name__ == "__main__":
    main()
