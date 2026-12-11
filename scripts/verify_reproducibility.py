#!/usr/bin/env python3
"""Check that a finished run reproduces from the public API, one molecule at a time.

The claim this paper makes is a per-molecule faithfulness score. That claim is
only meaningful if someone who clones the repository and scores a single molecule
gets the number in the tables. This samples rows from a finished run, recomputes
each one standalone, and reports any disagreement.

    .venv/bin/python scripts/verify_reproducibility.py --run-dir runs/v2 -n 20

Pass/fail is judged on F, the quantity the paper reports. The three internal
quantities are recomputed and reported as diagnostics, but a deviation confined
to them is not a failure: float32 reduction order in the masked forward passes
decides which of two near-tied atoms the ceiling search deletes first, and a
different choice moves auc_greedy by ~1e-6 while leaving F unchanged to ~1e-8.
Near-ties arise most often on topologically equivalent atoms, which are flagged,
but also between chemically distinct atoms of nearly equal deletion effect.
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.getcwd())

from rdkit import Chem                                            # noqa: E402
from xaifaith.data import load_dataset                            # noqa: E402
from xaifaith.explain import compute_attribution                  # noqa: E402
from xaifaith.faithfulness import (                               # noqa: E402
    FaithfulnessConfig, compute_references, faithfulness_for_attribution,
)
from xaifaith.train import load_model                             # noqa: E402

FIELDS = ("faithfulness", "auc_random", "auc_greedy", "auc_attribution")


def has_equivalent_atoms(smiles: str):
    """True when the molecule has at least one pair of topologically equivalent atoms."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    return len(ranks) != len(set(ranks))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/v2")
    ap.add_argument("-n", "--n-molecules", type=int, default=20)
    ap.add_argument("--tol", type=float, default=1e-6,
                    help="tolerance on F, the reported quantity")
    ap.add_argument("--aux-tol", type=float, default=1e-4,
                    help="tolerance on the internal AUCs; exceeding this is reported "
                         "as a failure even when F agrees")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rows_path = os.path.join(args.run_dir, "meta", "all_rows.parquet")
    if not os.path.exists(rows_path):
        print(f"no {rows_path}; run the meta stage first", file=sys.stderr)
        return 2

    df = pd.read_parquet(rows_path)
    df = df[df.explainer != "random"]
    sample = df.sample(min(args.n_molecules, len(df)), random_state=args.seed)

    dev = torch.device(args.device)
    cfg = FaithfulnessConfig()
    print(f"run={args.run_dir}  n={len(sample)}  tol(F)={args.tol:g}  "
          f"tol(aux)={args.aux_tol:g}  beam_width={cfg.beam_width}  device={args.device}\n")

    datasets: dict[str, dict] = {}
    models: dict[tuple[str, str], object] = {}
    failures, worst_f, worst_aux = [], 0.0, 0.0

    for r in sample.itertuples():
        if r.dataset not in datasets:
            ds, _ = load_dataset(r.dataset)
            datasets[r.dataset] = {str(g.smiles): g for g in ds}
        key = (r.dataset, r.architecture)
        if key not in models:
            ckpt = os.path.join(args.run_dir, "models", r.dataset, r.architecture)
            models[key], _ = load_model(ckpt, device=str(dev))

        data = datasets[r.dataset].get(r.smiles)
        if data is None:
            print(f"  SKIP  {r.dataset}/{r.architecture}  SMILES not in dataset")
            continue

        model = models[key]
        refs = compute_references(model, data, dev, cfg)
        attribution = compute_attribution(r.explainer, model, data, dev)
        stats = faithfulness_for_attribution(model, data, attribution, refs, dev, cfg)

        now = {
            "faithfulness": float(stats["faithfulness"]),
            "auc_random": float(refs.auc_random),
            "auc_greedy": float(refs.auc_greedy),
            "auc_attribution": float(stats["auc_attribution"]),
        }
        deltas = {f: now[f] - float(getattr(r, f)) for f in FIELDS}
        dF = abs(deltas["faithfulness"])
        dAux = max(abs(deltas[f]) for f in FIELDS if f != "faithfulness")
        worst_f, worst_aux = max(worst_f, dF), max(worst_aux, dAux)

        if dF > args.tol or dAux > args.aux_tol:
            tag = "FAIL"
            failures.append((r, now, deltas, dF, dAux))
        elif dAux > args.tol:
            tag = "tie "          # near-tie moved an internal AUC; F is unaffected
        else:
            tag = "ok  "

        print(f"  {tag}  {r.dataset:14s} {r.architecture:12s} {r.explainer:22s} "
              f"dF={deltas['faithfulness']:+.2e}  dAUC={dAux:.2e}")

    print(f"\nlargest |dF|: {worst_f:.3e}   largest internal |dAUC|: {worst_aux:.3e}")

    if failures:
        print(f"\n{len(failures)} row(s) failed:")
        for r, now, d, dF, dAux in failures:
            eq = has_equivalent_atoms(r.smiles)
            note = {True: "has equivalent atoms",
                    False: "no equivalent atoms",
                    None: "SMILES did not parse"}[eq]
            print(f"\n  {r.dataset}/{r.architecture}/{r.explainer}   ({note})")
            print(f"  {r.smiles}")
            for f in FIELDS:
                print(f"    {f:16s} now={now[f]:+.8f}  stored={float(getattr(r, f)):+.8f}"
                      f"  delta={d[f]:+.2e}")
        print("\nThe released code does not reproduce this run.")
        return 1

    print("\nEvery sampled molecule reproduces from the public API.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
