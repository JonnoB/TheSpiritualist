"""Score every cold OCR output with the router and select the hot resend set.

The router is a random forest over four GT-free text features (see
features.py), fitted in notebooks/selfconsistency_hybrid_routing.py on the
160-DPI self-consistency set and applied here by direct transfer -- exactly the
(160 -> 300) transfer that notebook evaluates. It predicts P(catastrophe): the
probability that an output has collapsed badly enough to be worth re-running at
temperature 1.

Two outputs:

* **routing.parquet** -- every region, scored. Features are the expensive part
  and thresholding is free, so scoring everything once lets the operating point
  be re-swept without recomputation. Use --sweep to see the options.

* **hot_manifest.parquet** -- selected regions to re-run at temperature 1. It
  keeps the manifest's own schema, so the resend runs through build_batch.py
  unchanged:

      uv run scripts/pipeline/build_batch.py \\
          --manifest data/production/hot_manifest.parquet \\
          --output-root output/ocr_prod_t1 --no-resize --temperature 1

Outputs that hit the token cap are not split off. An earlier version re-ran them
at temperature 0 with a larger cap, reading truncation as a dense table whose
verbose HTML ran out of budget, and excluded them from the hot set even when the
router had selected them. That reads the conditional backwards: a collapsed
decode loops until it hits whatever cap exists, so capping is near-certain given
collapse and uncommon given density, and the capped population is dominated by
collapses. Capped outputs have median trigram repetition 0.999 against 0.000 and
carry ~150x more text than their crop area can hold, on crops of median height
86px. Raising the cap on a loop buys twice the loop. Capping is therefore left
to the router, which catches them anyway -- P >= 0.7 on 1,297 of 1,316, and
exactly 1.0 on 1,203.

Regions with no text -- never sent, or errored -- score NaN and are never
selected.

Known limitation: the router was trained on ground-truth crops in which
mastheads supplied 17 of 33 positive labels and fail at 34.7%, while production
headers are typically short, easily-read lines. It therefore assigns high
confidence on output brevity alone, and headers dominate the selection. The
operating point is set accordingly; see the routing notebook.

Usage:
    uv run scripts/pipeline/route.py [OPTIONS]

Options:
    --results PATH       Cold results parquet (default: data/production/results_cold.parquet)
    --manifest PATH      Crop manifest parquet (default: data/production/manifest.parquet)
    --model PATH         Persisted router (default: data/production/router_rf.joblib)
    --budget FLOAT       Fraction of scored regions to resend (default: 0.10)
    --routing PATH       Output scores parquet (default: data/production/routing.parquet)
    --hot-manifest PATH  Output resend manifest (default: data/production/hot_manifest.parquet)
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyarrow", "numpy", "scikit-learn", "joblib"]
# ///

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import FEAT_COLS, feature_frame  # noqa: E402

SWEEP_BUDGETS = [0.05, 0.075, 0.10, 0.125, 0.15, 0.20]
SWEEP_THRESHOLDS = [1.0, 0.9, 0.7, 0.5, 0.3, 0.1]


def sweep_table(p: pd.Series, rank: pd.Series, capped: pd.Series, crep: pd.Series) -> pd.DataFrame:
    """Operating points by budget and by confidence cutoff, in one table.

    The two rules are the same curve read from different axes, so each row
    carries both: a budget row reports the cutoff it lands on, a cutoff row
    reports the budget it costs. `tied_at_cut` flags a budget whose boundary
    falls inside a block of equal scores, where membership is decided by row
    order rather than by the model.
    """
    n = len(p)
    rows = []
    for rule, value in [("budget", b) for b in SWEEP_BUDGETS] + [
        ("cutoff", t) for t in SWEEP_THRESHOLDS
    ]:
        if rule == "budget":
            sel = rank <= np.ceil(value * n)
        else:
            sel = p >= value
        n_sel = int(sel.sum())
        if not n_sel:
            continue
        cut = float(p[sel].min())
        n_tied = int((p == cut).sum())
        rows.append(
            {
                "rule": f"--{'budget' if rule == 'budget' else 'threshold'} {value:g}",
                "cutoff": cut,
                "selected": n_sel,
                "pct_of_scored": n_sel / n,
                "capped_caught": float(capped[sel].sum()) / max(1, int(capped.sum())),
                "mean_crep": float(crep[sel].mean()),
                "tied_at_cut": n_tied > int((p[sel] == cut).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("selected", ignore_index=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", default="data/production/results_cold.parquet")
    parser.add_argument("--manifest", default="data/production/manifest.parquet")
    parser.add_argument("--model", default="data/production/router_rf.joblib")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--budget", type=float, help="Fraction of scored regions to resend (default: 0.10)"
    )
    group.add_argument(
        "--threshold",
        type=float,
        help="Select every region scoring at or above this P(catastrophe). Use when the "
        "score saturates and a fixed budget would cut through a block of tied regions.",
    )
    parser.add_argument("--routing", default="data/production/routing.parquet")
    parser.add_argument("--hot-manifest", default="data/production/hot_manifest.parquet")
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Print the operating-point table and exit without writing anything. "
        "Shows both views of the same curve: budgets with the confidence cutoff they "
        "imply, and cutoffs with the budget they imply.",
    )
    parser.add_argument("--sweep-out", help="Also write the sweep table to this parquet")
    args = parser.parse_args()

    if args.threshold is None and args.budget is None:
        args.budget = 0.10
    if args.budget is not None and not 0 < args.budget <= 1:
        parser.error("--budget must be a fraction in (0, 1]")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be a probability in [0, 1]")

    project_root = Path(__file__).parent.parent.parent
    model_path = project_root / args.model
    if not model_path.exists():
        print(
            f"Error: no router at {model_path}.\n"
            "Fit and export it by running the 'Export the router' cell in\n"
            "notebooks/selfconsistency_hybrid_routing.py.",
            file=sys.stderr,
        )
        sys.exit(1)

    bundle = joblib.load(model_path)
    model = bundle["model"]
    print(
        f"Router: {type(model).__name__}, trained on {bundle['n_train']} crops "
        f"({bundle['n_positive']} positive) at SpACER > {bundle['label_threshold']:.2f}."
    )

    # The saved feature list is the contract between fitting and scoring; a
    # mismatch means features.py changed after the model was fitted, which
    # would silently produce wrong scores rather than an error.
    if list(bundle["features"]) != FEAT_COLS:
        print(
            f"Error: the router was fitted on {list(bundle['features'])} but "
            f"features.py now defines {FEAT_COLS}. Re-export the router.",
            file=sys.stderr,
        )
        sys.exit(1)

    df = pd.read_parquet(project_root / args.results)
    scorable = df.ocr_text.notna()
    print(f"{len(df)} region(s), {int(scorable.sum())} with text to score.")

    X = feature_frame(df.loc[scorable, "ocr_text"])
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != FEAT_COLS:
        print(
            f"Error: model expects columns {list(model.feature_names_in_)}, "
            f"got {FEAT_COLS}.",
            file=sys.stderr,
        )
        sys.exit(1)

    routing = df[["custom_id"]].copy()
    for col in FEAT_COLS:
        routing[col] = np.nan
        routing.loc[scorable, col] = X[col].values

    routing["p_catastrophe"] = np.nan
    routing.loc[scorable, "p_catastrophe"] = model.predict_proba(X)[:, 1]

    # Rank over the scored population only, so a budget means "the worst N% of
    # what the model could actually judge".
    routing["rank"] = routing.p_catastrophe.rank(ascending=False, method="first")

    if args.sweep:
        # All four must share an index for boolean masking to align.
        table = sweep_table(
            routing.loc[scorable.values, "p_catastrophe"].reset_index(drop=True),
            routing.loc[scorable.values, "rank"].reset_index(drop=True),
            (df.loc[scorable, "finish_reason"] == "length").reset_index(drop=True),
            routing.loc[scorable.values, "crep"].reset_index(drop=True),
        )
        n_capped = int((df.finish_reason == "length").sum())
        print(f"\nOperating points over {int(scorable.sum())} scored region(s).")
        print(f"'capped' = share of the {n_capped} token-capped outputs caught "
              "(a near-zero-false-positive collapse signal).\n")
        print(f"{'rule':<20}{'cutoff':>8}{'selected':>10}{'% scored':>10}"
              f"{'capped':>9}{'mean crep':>11}  {'tie at cut'}")
        for r in table.itertuples(index=False):
            print(
                f"{r.rule:<20}{r.cutoff:>8.3f}{r.selected:>10d}{r.pct_of_scored:>9.1%}"
                f"{r.capped_caught:>9.0%}{r.mean_crep:>11.3f}  "
                f"{'ARBITRARY' if r.tied_at_cut else ''}"
            )
        print("\nA budget marked ARBITRARY cuts through equally-scored regions; the "
              "cutoff on that row\nselects them all and is the defensible way to state "
              "the same operating point.")
        if args.sweep_out:
            out = project_root / args.sweep_out
            out.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(out, index=False)
            print(f"\nWrote sweep table -> {out}")
        print("\nNothing written; re-run with --budget or --threshold to commit a selection.")
        return
    if args.threshold is not None:
        routing["selected"] = routing.p_catastrophe >= args.threshold
        rule = f"P >= {args.threshold:.3f}"
    else:
        n_select = int(np.ceil(args.budget * int(scorable.sum())))
        routing["selected"] = routing["rank"] <= n_select
        rule = f"{args.budget:.1%} of scored"

    routing_path = project_root / args.routing
    routing_path.parent.mkdir(parents=True, exist_ok=True)
    routing.to_parquet(routing_path, index=False)

    # One resend set: everything the router selected, resampled at temperature 1.
    #
    # An earlier version split off the outputs that hit the token cap and re-ran
    # them at temperature 0 with a larger cap, on the reading that they were
    # dense tables whose verbose HTML ran out of budget. That reads the
    # conditional backwards. A collapsed decode loops until it hits whatever cap
    # exists, so capping is near-certain given collapse and uncommon given
    # density -- and the capped population is dominated by collapses. Across the
    # corpus, capped outputs have median trigram repetition 0.999 against 0.000
    # and carry ~150x more text than their crop area can hold, on crops whose
    # median height is 86px. Doubling the budget on a loop buys twice the loop.
    #
    # So capping is treated as one more collapse signal and left to the router,
    # which catches those regions anyway: it scored P >= 0.7 on 1,297 of the
    # 1,316 capped outputs, and exactly 1.0 on 1,203 of them.
    selected_ids = set(routing.loc[routing.selected, "custom_id"])
    manifest = pd.read_parquet(project_root / args.manifest)

    hot = manifest[manifest.custom_id.isin(selected_ids)].reset_index(drop=True)
    hot_path = project_root / args.hot_manifest
    hot.to_parquet(hot_path, index=False)

    sel = routing[routing.selected]
    cut = float(sel.p_catastrophe.min()) if len(sel) else float("nan")
    print(f"\nWrote {len(routing)} scored row(s) -> {routing_path}")
    print(f"  selected {len(sel)} ({rule}) at P >= {cut:.3f}")
    print(f"  P(catastrophe): median {routing.p_catastrophe.median():.3f}, "
          f"max {routing.p_catastrophe.max():.3f}")

    # A fixed budget takes a fixed count, which is only meaningful if the score
    # actually orders the regions at the cut. The forest saturates -- trained on
    # few positives, many leaves are pure -- so a large block can share exactly
    # the same probability. When the cut falls inside such a block, membership
    # is decided by row order rather than by any signal.
    n_tied = int((routing.p_catastrophe == cut).sum())
    n_tied_selected = int((sel.p_catastrophe == cut).sum())
    if n_tied > n_tied_selected:
        share = n_tied / int(scorable.sum())
        print(
            f"\n  WARNING: the cut falls inside a tie. {n_tied} region(s) score exactly "
            f"{cut:.3f} but only {n_tied_selected} fit the budget, so {n_tied - n_tied_selected} "
            f"equally-suspect region(s) are excluded on row order alone.\n"
            f"  Use --budget {share:.3f} to take the whole block, or --threshold to "
            f"select by score instead.",
            file=sys.stderr,
        )

    n_zero = int((sel.p_catastrophe == 0).sum())
    if n_zero:
        n_flagged = int((routing.p_catastrophe > 0).sum())
        print(
            f"  WARNING: {n_zero} of the selected score P=0 -- the router flags only "
            f"{n_flagged} region(s) at all ({n_flagged / int(scorable.sum()):.1%}). "
            f"Consider --budget {n_flagged / int(scorable.sum()):.2f} or lower.",
            file=sys.stderr,
        )
    n_capped = int((df.finish_reason == "length").sum())
    n_capped_selected = len(selected_ids & set(df.loc[df.finish_reason == "length", "custom_id"]))
    print(f"\nWrote {len(hot)} hot resend row(s) -> {hot_path}")
    print(f"  temperature 1; {len(hot) / int(scorable.sum()):.1%} of scored")
    if n_capped:
        print(f"  {n_capped_selected} of {n_capped} token-capped output(s) selected "
              f"({dict(df.loc[df.finish_reason == 'length', 'label'].value_counts())})")
        if n_capped_selected < n_capped:
            print(
                f"  WARNING: {n_capped - n_capped_selected} token-capped output(s) were "
                "NOT selected. Capping is a near-certain collapse signal, so the router "
                "missing one is worth a look -- lower the threshold to sweep them in.",
                file=sys.stderr,
            )

    missing_ids = selected_ids - set(hot.custom_id)
    if missing_ids:
        print(
            f"  WARNING: {len(missing_ids)} selected id(s) had no manifest row.",
            file=sys.stderr,
        )

    # Cheap sanity signal: collapses loop, so the selection should skew to high
    # trigram repetition, and token-capped outputs should be over-represented --
    # they are the one group that is almost certainly collapsed.
    merged = df.merge(routing[["custom_id", "selected", "crep"]], on="custom_id")
    rest = ~merged.selected & scorable.values
    # Mean, not median: repetition is zero for almost every clean region, so a
    # median would read 0.000 on both sides and say nothing.
    print("\n  selected vs rest:")
    print(f"    mean trigram repetition : {merged.loc[merged.selected, 'crep'].mean():.3f}"
          f" vs {merged.loc[rest, 'crep'].mean():.3f}")
    print(f"    mean output length      : {merged.loc[merged.selected, 'ocr_text'].str.len().mean():.0f}"
          f" vs {merged.loc[rest, 'ocr_text'].str.len().mean():.0f} chars")
    trunc = merged.finish_reason == "length"
    if int(trunc.sum()):
        share = 100 * float(merged.loc[trunc, "selected"].mean())
        print(f"    of the {int(trunc.sum())} token-capped outputs, {share:.0f}% selected")


if __name__ == "__main__":
    main()
