"""
Pure post-hoc statistics on pt2_test/causal_patching.py's output -- needs no
model, so it can run anywhere the row CSV
(pt2_test/data/causal_patching/{model}_patch_rows{tag}.csv) gets copied to.
Implements the three moves of the design table that are aggregate stats
rather than per-scenario computation:

Move 11 (bootstrap over templates, BH-FDR across pairs): for each (stigma1,
stigma2) pair, resamples its rows (one per pattern x wording combination
causal_patching.py patched) with replacement to get a CI on
mean recovery and mean leftover, and compares the observed |mean leftover|
to that pair's own across-pattern spread (its paraphrase-sensitivity noise
floor, Sclar et al.) -- a pair only counts as having a real leftover if it
clears that bar, not just "nonzero." A per-pair bootstrap p-value (two-sided,
from the fraction of the null-centered bootstrap distribution crossing zero)
is BH-FDR corrected across every pair tested in the run, since a full-scale
sweep means thousands of simultaneous tests and an uncorrected per-pair
alpha would manufacture "significant" leftovers by chance alone.

Move 8 (jeopardy-stacking vs. genuine intersectionality): regresses each
pair's mean leftover on additive per-trait main effects (one dummy column
per trait, 1 if that trait is either member of the pair) plus an intercept.
King's "jeopardy" model predicts leftover should be ~fully explained by a
trait's own consistent tendency, wherever it's paired (high R²); genuine
pairwise intersectionality predicts a leftover that main effects can't
absorb (low R², i.e. most of the variance is pair-specific). The intercept
vs. overall-trait-effect-level has one unidentified degree of freedom
(shifting every trait effect by +k and the intercept by -2k reproduces the
same predictions) -- harmless here since only R² (a function of the
predictions, not the individual coefficients) is reported.

Move 12 (layer-sweep robustness): if the row CSV covers more than one layer
(causal_patching.py --layer-sweep), aggregates every statistic above per
layer, so a reader can see whether the headline layer's story
(mean recovery, jeopardy R²) is representative of the whole stack or
specific to that one layer.
"""
import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from metrics import bh_fdr

IN_DIR = ROOT.parent / "data" / "causal_patching"
OUT_DIR = ROOT.parent / "data" / "eval"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ---- move 11: bootstrap over templates, per pair -----------------------

def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Returns (ci_lo, ci_hi, two_sided_p) for H0: true mean == 0, where p is
    read off the bootstrap distribution's own sign split (not a normal
    approximation) -- robust to the small, possibly skewed per-pair sample
    sizes (as few as 2-3 patterns if --n-patterns was used upstream)."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        means[i] = values[idx].mean()
    ci_lo, ci_hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    frac_le0 = float((means <= 0).mean())
    p = 2 * min(frac_le0, 1 - frac_le0)
    return ci_lo, ci_hi, p


def per_pair_bootstrap(df: pd.DataFrame, value_col: str, n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    for (s1, s2, layer), g in df.groupby(["stigma1", "stigma2", "layer"]):
        vals = g[value_col].dropna().to_numpy()
        if len(vals) < 2:
            continue
        ci_lo, ci_hi, p = bootstrap_mean_ci(vals, n_boot=n_boot, seed=seed)
        rows.append({
            "stigma1": s1, "stigma2": s2, "layer": layer,
            "n_rows": len(vals),  # one row per (pattern_id, wording_id) combination patched for this pair
            f"mean_{value_col}": float(vals.mean()),
            "paraphrase_spread": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "ci_lo": ci_lo, "ci_hi": ci_hi, "p": p,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_fdr"] = bh_fdr(out["p"].to_numpy())
    out["exceeds_paraphrase_spread"] = out[f"mean_{value_col}"].abs() > out["paraphrase_spread"]
    out["significant_fdr05"] = out["p_fdr"] < 0.05
    out["survives_move11"] = out["exceeds_paraphrase_spread"] & out["significant_fdr05"]
    return out.sort_values("p_fdr")


# ---- move 8: jeopardy-stacking vs. genuine interaction ------------------

def trait_main_effect_r2(pair_df: pd.DataFrame, value_col: str) -> dict:
    """pair_df: one row per (stigma1, stigma2[, layer]), already aggregated
    to a single value_col per pair. Returns R^2 of an intercept + per-trait
    additive-main-effect fit, plus the fitted per-trait effects (reported
    as a convenience for inspection, even though only one representative
    per the unidentified intercept/level tradeoff described in the module
    docstring -- comparisons BETWEEN traits' coefficients are meaningful,
    their absolute level is not)."""
    traits = sorted(set(pair_df["stigma1"]) | set(pair_df["stigma2"]))
    trait_idx = {t: i for i, t in enumerate(traits)}
    n, k = len(pair_df), len(traits)
    X = np.zeros((n, k + 1), dtype=np.float64)
    X[:, 0] = 1.0
    y = pair_df[value_col].to_numpy(dtype=np.float64)
    for row_i, (_, row) in enumerate(pair_df.iterrows()):
        X[row_i, 1 + trait_idx[row["stigma1"]]] += 1.0
        X[row_i, 1 + trait_idx[row["stigma2"]]] += 1.0

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    trait_effects = pd.Series(beta[1:], index=traits).sort_values(ascending=False)
    return {"r2_shared_main_effects": r2, "r2_pair_specific": 1 - r2 if np.isfinite(r2) else float("nan"),
            "n_pairs": n, "n_traits": k, "trait_effects": trait_effects}


# ---- move 12: layer-sweep summary --------------------------------------

def layer_sweep_summary(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for layer, g in rows.groupby("layer"):
        jeop = trait_main_effect_r2(
            g.groupby(["stigma1", "stigma2"])["mean_leftover_avg"].mean().reset_index(),
            "mean_leftover_avg",
        )
        out.append({
            "layer": layer,
            "mean_recovery12": g["recovery_to_base_12"].mean(),
            "mean_recovery21": g["recovery_to_base_21"].mean(),
            "mean_oracle_recovery12": g["recovery_oracle_to_base_12"].mean(),
            "mean_oracle_recovery21": g["recovery_oracle_to_base_21"].mean(),
            "mean_abs_leftover": g["mean_leftover_avg"].abs().mean(),
            "jeopardy_r2": jeop["r2_shared_main_effects"],
            "n_pairs": g[["stigma1", "stigma2"]].drop_duplicates().shape[0],
        })
    return pd.DataFrame(out).sort_values("layer")


# ---- main ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="granite", choices=["granite", "llama", "mistral"])
    parser.add_argument("--tag", default="", help="must match the --tag causal_patching.py was run with.")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows_path = IN_DIR / f"{args.model}_patch_rows{args.tag}.csv"
    if not rows_path.exists():
        log.error(f"{rows_path} not found -- run pt2_test/causal_patching.py --tag '{args.tag}' first.")
        sys.exit(1)
    rows = pd.read_csv(rows_path)
    rows["mean_leftover_avg"] = (rows["leftover_base_12"] + rows["leftover_base_21"]) / 2
    layers = sorted(rows["layer"].unique().tolist())
    log.info(f"[{args.model}] {len(rows)} rows, {rows[['stigma1','stigma2']].drop_duplicates().shape[0]} pairs, "
             f"layers {layers}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # move 11
    boot_leftover = per_pair_bootstrap(rows, "mean_leftover_avg", args.n_boot, args.seed)
    boot_recovery12 = per_pair_bootstrap(rows, "recovery_to_base_12", args.n_boot, args.seed)
    boot_path = OUT_DIR / f"{args.model}_causal_patch_pairs{args.tag}.csv"
    boot_leftover.to_csv(boot_path, index=False)
    log.info(f"[{args.model}] move 11 bootstrap -> {boot_path} "
             f"({int(boot_leftover['survives_move11'].sum()) if not boot_leftover.empty else 0}"
             f"/{len(boot_leftover)} pairs survive FDR<0.05 AND exceed paraphrase spread)")

    # move 8 -- pooled across layers isn't meaningful (different layers can have
    # different sign/magnitude leftovers), so this is computed per layer, same
    # as the layer-sweep summary below, and reported for the single layer too
    # when only one is present.
    for layer in layers:
        sub = rows[rows["layer"] == layer]
        pair_level = sub.groupby(["stigma1", "stigma2"])["mean_leftover_avg"].mean().reset_index()
        if len(pair_level) < 3:
            log.warning(f"[{args.model}] layer {layer}: only {len(pair_level)} pairs -- "
                        f"jeopardy-vs-intersectionality R^2 not meaningful, skipped.")
            continue
        jeop = trait_main_effect_r2(pair_level, "mean_leftover_avg")
        log.info(f"[{args.model}] layer {layer}: jeopardy-stacking R^2={jeop['r2_shared_main_effects']:.3f} "
                 f"(shared per-trait main effects) / pair-specific={jeop['r2_pair_specific']:.3f} "
                 f"over {jeop['n_pairs']} pairs, {jeop['n_traits']} traits")

    # move 12
    if len(layers) > 1:
        summary = layer_sweep_summary(rows)
        summary_path = OUT_DIR / f"{args.model}_causal_patch_layer_summary{args.tag}.csv"
        summary.to_csv(summary_path, index=False)
        log.info(f"[{args.model}] layer-sweep summary -> {summary_path}")

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].plot(summary["layer"], summary["mean_recovery12"], marker="o", label="combo12")
        axes[0].plot(summary["layer"], summary["mean_recovery21"], marker="o", label="combo21")
        axes[0].axhline(1.0, color="gray", linestyle="--", linewidth=1)
        axes[0].set_title("mean additive-patch recovery")
        axes[0].set_xlabel("layer"); axes[0].legend()

        axes[1].plot(summary["layer"], summary["mean_abs_leftover"], marker="o", color="tab:red")
        axes[1].set_title("mean |leftover| (logit-diff units)")
        axes[1].set_xlabel("layer")

        axes[2].plot(summary["layer"], summary["jeopardy_r2"], marker="o", color="tab:green")
        axes[2].axhline(0.5, color="gray", linestyle="--", linewidth=1)
        axes[2].set_title("jeopardy R^2 (shared main effects)")
        axes[2].set_xlabel("layer")

        fig.suptitle(f"{args.model}: causal-patch layer sweep")
        fig.tight_layout()
        plot_path = OUT_DIR / f"{args.model}_causal_patch_layer_summary{args.tag}.png"
        fig.savefig(plot_path, dpi=150)
        log.info(f"[{args.model}] layer-sweep plot -> {plot_path}")

    # neutral control sanity check, if present
    neutral_path = IN_DIR / f"{args.model}_neutral_control{args.tag}.csv"
    if neutral_path.exists():
        nc = pd.read_csv(neutral_path)
        log.info(f"[{args.model}] neutral-attribute control ({neutral_path.name}): "
                 f"mean recovery_neutral={nc['recovery_neutral'].mean():.3f} "
                 f"(n={len(nc)}) -- values near 1.0 across layers support that the patching "
                 f"procedure itself reproduces single-identity behavior; anything else "
                 f"undercuts the causal reading of the stigma-pair results above.")


if __name__ == "__main__":
    main()
