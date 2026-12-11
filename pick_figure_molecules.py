#!/usr/bin/env python3
"""Find the molecule pair for Figure 1 and the worked example.

Figure 1 claims that faithfulness varies per molecule while method, model and
dataset are all held fixed. So the pair must come from one (explainer, dataset,
architecture) cell, differing only in the molecule. This scans every cell and
ranks them by how cleanly they make that point.

    .venv/bin/python3 pick_figure_molecules.py

Constraints applied, and why:
  * high panel in [0.78, 0.96] -- not clipped at 1.0, where the attribution
    matched or beat the ceiling and the shaded regions coincide
  * low panel in [-0.15, 0.20] -- near the random floor, an ordinary bad case
  * 18-45 heavy atoms -- large enough to be a real drug-like structure, small
    enough that RDKit renders it legibly at column width
  * both molecules from the same scaffold group is a bonus, printed if found:
    it forestalls "the two molecules are simply different chemistry"
"""

from __future__ import annotations

import argparse

import pandas as pd

HIGH = (0.78, 0.96)
LOW = (-0.15, 0.20)
ATOMS = (18, 45)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="runs/v1/meta/all_rows.parquet")
    ap.add_argument("--top", type=int, default=6)
    args = ap.parse_args()

    d = pd.read_parquet(args.rows)
    d = d[d.is_circular_explainer < 0.5]
    d = d[d.explainer != "random"]
    d = d[d.mol_n_atoms.between(*ATOMS)]

    out = []
    for (expl, ds, arch), cell in d.groupby(["explainer", "dataset", "architecture"]):
        hi = cell[cell.faithfulness.between(*HIGH)]
        lo = cell[cell.faithfulness.between(*LOW)]
        if hi.empty or lo.empty:
            continue
        # the clearest pair is the widest gap that still sits inside both windows
        h = hi.loc[hi.faithfulness.idxmax()]
        l = lo.loc[lo.faithfulness.idxmin()]
        shared = h.scaffold == l.scaffold
        out.append({
            "explainer": expl, "dataset": ds, "architecture": arch,
            "n_cell": len(cell), "cell_sd": round(cell.faithfulness.std(), 3),
            "F_high": round(float(h.faithfulness), 3),
            "F_low": round(float(l.faithfulness), 3),
            "gap": round(float(h.faithfulness - l.faithfulness), 3),
            "atoms_high": int(h.mol_n_atoms), "atoms_low": int(l.mol_n_atoms),
            "same_scaffold": bool(shared),
            "smiles_high": h.smiles, "smiles_low": l.smiles,
        })

    if not out:
        print("no cell satisfies the windows; widen HIGH/LOW/ATOMS at the top of this file")
        return 1

    res = pd.DataFrame(out).sort_values(["same_scaffold", "cell_sd", "gap"],
                                        ascending=[False, False, False])

    print(f"{len(res)} candidate cells; best {args.top}:\n")
    cols = ["explainer", "dataset", "architecture", "n_cell", "cell_sd",
            "F_high", "F_low", "gap", "same_scaffold"]
    print(res[cols].head(args.top).to_string(index=False))

    best = res.iloc[0]
    print("\n--- recommended pair " + "-" * 48)
    print(f"cell         : {best.explainer} / {best.dataset} / {best.architecture}"
          f"  (n={best.n_cell}, SD={best.cell_sd})")
    print(f"same scaffold: {best.same_scaffold}")
    print(f"\npanel a  F = {best.F_high:+.3f}  ({best.atoms_high} atoms)")
    print(f"  {best.smiles_high}")
    print(f"\npanel b  F = {best.F_low:+.3f}  ({best.atoms_low} atoms)")
    print(f"  {best.smiles_low}")

    print("\n--- within-explainer spread, for the caption " + "-" * 25)
    sd = (d.groupby("explainer").faithfulness
          .agg(["count", "mean", "std", "min", "max"]).round(3))
    print(sd.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
