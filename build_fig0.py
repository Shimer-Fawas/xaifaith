#!/usr/bin/env python3
"""Build Figure 1: what F measures, on two real molecules.

Self-contained -- replaces fig0_deletion_curve.py, which only had the plotting
half. Recomputes the deletion curves through the repo's own faithfulness code
(same SHA-256 seeding, same mask construction, same normalisation), so the F
printed on the figure equals the parquet value exactly rather than approximately.

    .venv/bin/python3 build_fig0.py \
        --dataset bbbp --architecture gat --explainer integrated_gradients \
        --out paper

With no --smiles-high/--smiles-low it picks the pair itself from the parquet:
the highest F below 0.96 (unclipped) and the lowest F in the cell.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.getcwd())

from xaifaith.batching import forward_masked                      # noqa: E402
from xaifaith.explain import compute_attribution                  # noqa: E402
from xaifaith.faithfulness import (                               # noqa: E402
    FaithfulnessConfig, _masks_from_order, _normalised_auc,
    compute_references, faithfulness_for_attribution,
)
from xaifaith.train import load_model                             # noqa: E402

C_RANDOM, C_CEILING, C_ATTR = "#8a8f98", "#1f3b57", "#d1702a"
C_ATTR_TEXT, C_META = "#7a3d10", "#5a6069"

PRETTY = {
    "integrated_gradients": "Integrated Gradients", "saliency": "Saliency",
    "gradient_input": "Gradient×Input", "smoothgrad": "SmoothGrad",
    "grad_cam": "Grad-CAM", "gnn_explainer": "GNNExplainer",
}


# ----------------------------------------------------------------- data access
def _find_dataset_loader():
    """The repo's own featuriser. Tries the usual names, then reports what exists."""
    import xaifaith.data as D
    for name in ("load_dataset", "get_dataset", "build_dataset", "load_molecules",
                 "dataset", "make_dataset", "load"):
        fn = getattr(D, name, None)
        if callable(fn):
            return name, fn
    public = [n for n in dir(D) if not n.startswith("_") and callable(getattr(D, n))]
    raise SystemExit(
        "could not find the dataset loader in xaifaith.data.\n"
        f"callables there: {public}\n"
        "Pass the right one by editing _find_dataset_loader()."
    )


def _find_checkpoint(run_dir: str, dataset: str, architecture: str) -> str:
    pats = [
        os.path.join(run_dir, "models", dataset, architecture),
        os.path.join(run_dir, "checkpoints", f"{dataset}__{architecture}"),
        os.path.join(run_dir, "models", f"{dataset}__{architecture}"),
        os.path.join(run_dir, f"{dataset}__{architecture}"),
    ]
    for p in pats:
        if os.path.isdir(p):
            return p
    hits = glob.glob(os.path.join(run_dir, "**", f"*{dataset}*{architecture}*"),
                     recursive=True)
    hits = [h for h in hits if os.path.isdir(h)]
    if hits:
        return hits[0]
    raise SystemExit(f"no checkpoint directory for {dataset}/{architecture} under {run_dir}")


# --------------------------------------------------------------------- curves
def curves_for(model, data, device, explainer: str, cfg: FaithfulnessConfig):
    """Return x, the 8 random curves, the ceiling curve, the attribution curve, and F.

    Mirrors compute_references and faithfulness_for_attribution exactly: the same
    seed, the same permutations, the same ranking direction.
    """
    import hashlib

    n = int(data.num_nodes)
    refs = compute_references(model, data, device, cfg)
    if refs.degenerate:
        raise SystemExit("molecule is degenerate (output barely moves); pick another")

    def curve(order):
        masks, fracs = _masks_from_order(order, n, cfg.max_curve_points)
        vals = forward_masked(model, data, masks, device, chunk=cfg.chunk).cpu().numpy()
        return fracs, (vals - refs.empty_output) / refs.denom

    seed = int.from_bytes(hashlib.sha256(data.smiles.encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    rand = [curve(list(rng.permutation(n)))[1] for _ in range(cfg.n_random_orders)]

    x, ceil = curve(refs.greedy_order)

    attribution = compute_attribution(explainer, model, data, device)
    direction = 1.0 if refs.denom > 0 else -1.0
    _, attr = curve(list(np.argsort(-direction * attribution)))

    stats = faithfulness_for_attribution(model, data, attribution, refs, device, cfg)
    return x, np.stack(rand), ceil, attr, float(stats["faithfulness"])


# ---------------------------------------------------------------------- figure
def _panel(ax, x, rand, ceil, attr, F, title, region):
    r_mean = rand.mean(axis=0)
    ax.fill_between(x, ceil, r_mean, color=C_CEILING, alpha=0.11, lw=0, zorder=0)
    ax.fill_between(x, attr, r_mean, color=C_ATTR, alpha=0.32, lw=0, zorder=1)
    for row in rand:
        ax.plot(x, row, color=C_RANDOM, lw=0.5, alpha=0.4, zorder=2)
    ax.plot(x, r_mean, color=C_RANDOM, lw=1.8, zorder=4)
    ax.plot(x, ceil, color=C_CEILING, lw=1.8, zorder=4)
    ax.plot(x, attr, color=C_ATTR, lw=2.2, zorder=5)
    ax.set_xlabel("fraction of atoms removed")
    ax.set_title(title, loc="left")
    ax.set_xlim(0, 1)
    lo = min(0.0, float(min(attr.min(), ceil.min(), rand.min())))
    hi = max(1.0, float(max(attr.max(), r_mean.max())))
    ax.set_ylim(lo - 0.04, hi + 0.06)
    ax.text(0.97, 0.97, f"$F$ = {F:+.2f}", transform=ax.transAxes, ha="right",
            va="top", fontsize=9, color=C_ATTR, fontweight="bold")
    if region:
        ax.text(region[0], region[1], region[2], fontsize=7, color=region[3],
                ha="center", zorder=6, transform=ax.transAxes)


def build(panels, out_dir, explainer, cfg, name="fig0_deletion_curve",
          formats=("pdf", "png")):
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "regular", "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)

    (xh, rh, ch, ah, Fh, th), (xl, rl, cl, al, Fl, tl) = panels
    _panel(axes[0], xh, rh, ch, ah, Fh, th, (0.42, 0.52, "achieved", C_ATTR_TEXT))
    _panel(axes[1], xl, rl, cl, al, Fl, tl, (0.52, 0.18, "headroom left unused", C_CEILING))

    axes[0].set_ylabel("normalised model output")
    axes[0].text(0.97, 0.80, "a faster fall = more faithful",
                 transform=axes[0].transAxes, ha="right", va="top",
                 fontsize=7, style="italic", color=C_META)
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.10, 1.04, letter, transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="bottom", ha="left")

    handles = [
        mlines.Line2D([], [], color=C_RANDOM, lw=1.8,
                      label=f"random deletion orderings ({cfg.n_random_orders} draws, mean in bold)"),
        mlines.Line2D([], [], color=C_CEILING, lw=1.8,
                      label=("search ceiling (greedy)" if cfg.beam_width == 1
                             else f"search ceiling (beam, width {cfg.beam_width})")),
        mlines.Line2D([], [], color=C_ATTR, lw=2.2,
                      label=PRETTY.get(explainer, explainer)),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7,
               bbox_to_anchor=(0.5, -0.035), frameon=False)
    fig.tight_layout(rect=(0, 0.045, 1, 1))

    os.makedirs(out_dir, exist_ok=True)
    for ext in formats:
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    plt.close(fig)


# ------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/v1")
    ap.add_argument("--dataset", default="bbbp")
    ap.add_argument("--architecture", default="gat")
    ap.add_argument("--explainer", default="integrated_gradients")
    ap.add_argument("--smiles-high", default=None)
    ap.add_argument("--smiles-low", default=None)
    ap.add_argument("--out", default="paper")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rows = pd.read_parquet(os.path.join(args.run_dir, "meta", "all_rows.parquet"))
    cell = rows[(rows.explainer == args.explainer)
                & (rows.dataset == args.dataset)
                & (rows.architecture == args.architecture)]
    if cell.empty:
        return print(f"no rows for {args.explainer}/{args.dataset}/{args.architecture}") or 1

    if args.smiles_high and args.smiles_low:
        s_hi, s_lo = args.smiles_high, args.smiles_low
    else:
        cell = cell[cell.mol_n_atoms.between(18, 45)]
        cell = cell[cell.mol_n_atoms.between(18, 45)]
        unclipped = cell[cell.faithfulness < 0.96]
        s_hi = unclipped.loc[unclipped.faithfulness.idxmax()].smiles
        s_lo = cell.loc[cell.faithfulness.idxmin()].smiles

    want = {s_hi, s_lo}
    expected = {r.smiles: float(r.faithfulness)
                for r in cell.itertuples() if r.smiles in want}

    loader_name, loader = _find_dataset_loader()
    print(f"dataset loader: xaifaith.data.{loader_name}")
    ds, _ds_task = loader(args.dataset)
    by_smiles = {str(g.smiles): g for g in ds}
    missing = want - set(by_smiles)
    if missing:
        return print(f"SMILES not found in the loaded dataset: {missing}") or 1

    ckpt = _find_checkpoint(args.run_dir, args.dataset, args.architecture)
    print(f"checkpoint    : {ckpt}")
    model, task_type = load_model(ckpt, device=args.device)
    device = torch.device(args.device)
    cfg = FaithfulnessConfig()
    print(f"task {task_type} | beam_width {cfg.beam_width} | "
          f"{cfg.n_random_orders} random orders | {cfg.max_curve_points} curve points\n")

    panels = []
    titles = ("a molecule the attribution explains well",
              "a molecule it does not")
    for smiles, title in zip((s_hi, s_lo), titles):
        x, rand, ceil, attr, F = curves_for(
            model, by_smiles[smiles], device, args.explainer, cfg)
        exp = expected.get(smiles)
        flag = "" if exp is None or abs(F - exp) < 5e-3 else "   <-- MISMATCH"
        print(f"F = {F:+.4f}  (parquet {exp:+.4f}){flag}\n  {smiles}")
        panels.append((x, rand, ceil, attr, F, title))

    build(panels, args.out, args.explainer, cfg)
    print(f"\nwrote {args.out}/fig0_deletion_curve.pdf and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
