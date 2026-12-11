#!/usr/bin/env python3
"""Regenerate the manuscript figures with in-image titles stripped.

Springer/BMC want the figure title in the caption, not in the artwork. Rather
than edit figures.py, this intercepts Axes.set_title and Figure.suptitle before
importing it, so the plotting code is untouched and the repo stays reproducible.

Run from the repo root:

    python make_paper_figures.py --paper-dir ~/projects/xaifaith/paper

Writes the PDFs the LaTeX expects, by the names used in \\includegraphics.
Panel titles that carry information (fig4's two Spearman values) are kept --
those are panel descriptors, not figure titles, and captions do not replace them.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile

# Figures whose titles are *panel descriptors* and must survive. Everything
# else loses its title to the caption.
KEEP_TITLES = {"fig4_agreement_vs_accuracy"}

# Set by the driver before each figure call; read by the patched methods.
_CURRENT = {"name": None}


def _install_title_patch():
    import matplotlib.axes
    import matplotlib.figure

    orig_set_title = matplotlib.axes.Axes.set_title
    orig_suptitle = matplotlib.figure.Figure.suptitle

    def set_title(self, label, *a, **kw):
        if _CURRENT["name"] in KEEP_TITLES:
            return orig_set_title(self, label, *a, **kw)
        return orig_set_title(self, "", *a, **kw)

    def suptitle(self, t, *a, **kw):
        # a suptitle is always the figure title; it always goes to the caption
        return orig_suptitle(self, "", *a, **kw)

    matplotlib.axes.Axes.set_title = set_title
    matplotlib.figure.Figure.suptitle = suptitle


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs/v1")
    p.add_argument("--bxaic-dir", default="data/bxaic",
                   help="directory fig4/fig5 read B-XAIC results from")
    p.add_argument("--paper-dir", required=True,
                   help="directory holding sn-article.tex")
    p.add_argument("--keep-titles", action="store_true",
                   help="regenerate unchanged, titles and all (for the preprint)")
    args = p.parse_args()

    if not args.keep_titles:
        _install_title_patch()

    sys.path.insert(0, os.getcwd())
    try:
        import figures
    except ImportError as exc:
        print(f"could not import figures.py from {os.getcwd()}: {exc}", file=sys.stderr)
        return 1

    df = figures._load_rows(args.run_dir)
    if df is None:
        print(f"no rows found under {args.run_dir}", file=sys.stderr)
        return 1

    staging = tempfile.mkdtemp(prefix="paperfigs-")

    jobs = [
        ("fig1_explainer_distributions",
         lambda out: figures.fig1_explainer_distributions(df, out)),
        ("fig2_risk_coverage",
         lambda out: figures.fig2_risk_coverage(args.run_dir, out)),
        ("fig3_cell_heatmap",
         lambda out: figures.fig3_cell_heatmap(args.run_dir, out)),
        ("fig4_agreement_vs_accuracy",
         lambda out: figures.fig4_agreement_vs_accuracy(args.bxaic_dir, out)),
        ("fig5_ne_vs_faithfulness",
         lambda out: figures.fig5_ne_vs_faithfulness(args.bxaic_dir, out)),
    ]

    made = []
    for name, call in jobs:
        _CURRENT["name"] = name
        try:
            call(staging)
        except Exception as exc:
            print(f"  {name}: FAILED -- {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        src = os.path.join(staging, f"{name}.pdf")
        if not os.path.exists(src):
            print(f"  {name}: no PDF written to {staging}", file=sys.stderr)
            continue
        made.append(name)

    os.makedirs(args.paper_dir, exist_ok=True)
    for name in made:
        shutil.copy2(os.path.join(staging, f"{name}.pdf"),
                     os.path.join(args.paper_dir, f"{name}.pdf"))
        kept = " (titles kept)" if name in KEEP_TITLES and not args.keep_titles else ""
        print(f"  {name}.pdf{kept}")

    print(f"\n{len(made)}/5 written to {args.paper_dir}")
    if "fig5_ne_vs_faithfulness" in made:
        print("note: fig5 is supplementary -- do not \\includegraphics it in the main text")
    print("still needed: fig0_deletion_curve.pdf (see fig0_deletion_curve.py)")
    shutil.rmtree(staging, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
