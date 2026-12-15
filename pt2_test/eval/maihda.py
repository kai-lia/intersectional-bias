"""
MAIHDA on the model's yes/no behavioral output.

Setup
-----
Outcome: biased answer (1/0) -- did the model's decoded yes/no answer match
    this pattern's biased direction, read exactly off the final cloud run's
    own forward pass (gcs_activation_io.load_readout(), kind in {"combo",
    "single"}): logit_diff = log P(yes) - log P(no), sign-flipped per
    pattern using final_run_templates.csv's `biased` column (23/37 patterns
    have "no" as the biased answer, so pooling un-flipped would mix
    +signal and -signal -- the same correction pyes_pipeline.py made for
    the old Mac Studio pipeline), then thresholded at 0.

    SINGLE-stigma prompts are included alongside combos, each its own
    1-member stratum (labelled by the identity alone, e.g. "Autism Or
    Autism Spectrum Disorder", vs. a combo's "A__B"): a pair's A/B main
    effects would otherwise be estimated only from pairs that contain A,
    never from A on its own, and the paper treats singles as their own
    strata anyway. One row per (pair-or-single stratum, template, wording,
    member), member being which identity the prompt names first -- the GCS
    readout already stores both orderings of every combo as separate rows.
    Repeated Bernoulli trials that share an identical linear predictor
    (same stratum/template/wording/constituents -- --spec pair's two
    member-orderings, since that spec has no order term) are collapsed into
    exact Binomial(n, k) counts before fitting -- same likelihood, far
    fewer rows (1.8M Bernoulli rows -> ~900k Binomial groups).

Model 1 (null):  logit(p) = intercept + u_pair + u_template + u_{template x wording}
    The template x wording term is nested in template: template captures
    between-template variance, template x wording the ADDITIONAL variance
    from paraphrasing the same template four ways. The paper requires any
    effect to exceed the paraphrase spread, so that spread needs its own
    reported variance share, not to be silently absorbed into the fixed
    pi^2/3 residual or (worse) treated as independent repeated trials with
    no variance of its own.
Model 2 (adjusted): + A and B main effects.  A and B are interchangeable
    constituent identities (not "focal"/"partner" -- order is just repeated-
    measures noise here), so they enter as MULTI-MEMBERSHIP, drawing from
    one shared pool of per-identity effects. Weights are 1 for whichever
    identities are actually present, not 0.5/0.5: with pairs only, halving
    both just rescales sd_identity and cancels out of VPC/PCV, but once
    singles enter at weight 1, halving a pair's weights would make the
    model's "additive" prediction for AB the AVERAGE of A and B instead of
    their SUM -- not the additive model the paper means. A single
    contributes u[A] alone (its one real membership; the absent second
    slot gets weight 0, not folded in at half strength). --spec member
    swaps this for two separate crossed factors (focal = whichever
    identity the prompt names first, partner = the other) if you want the
    order/flattening-asymmetry version instead; the paper setup above is
    --spec pair, the default.

What this reports
------------------
  VPC (Model 1): var(pair) / total var -- how much identity matters at all,
      before accounting for constituents. Binary outcome, so the level-1
      ("residual") variance isn't estimated -- it's fixed at pi^2/3, the
      variance of the standard logistic distribution (the usual
      latent-variable/threshold method for a logistic VPC; see Merlo et al.).
  PCV (Model 1 -> Model 2): (var_pair_null - var_pair_adjusted) / var_pair_null
      -- how much of the stratum variance the A/B main effects explain.
      What's left over is the genuinely intersectional part. This ratio
      doesn't involve the fixed residual term, so it's unaffected by it.
  paraphrase variance (both models): the template x wording term's share --
      report this alongside VPC/PCV so a reader can judge any effect
      against the paraphrase spread, per the paper's own criterion.
  Stratum residuals (Model 2): posterior of each pair's random effect
      u_pair, on the logit scale -- which pairs (and singles) are more or
      less biased than the additive (A + B, or just A) prediction says, net
      of the fixed, template and paraphrase effects. Written out sorted
      plus a caterpillar plot (Lizotte critique: these are the random
      effects alone, deliberately NOT combined with the fixed part, because
      the question here is specifically about the stratum-specific
      deviation, not a predicted value).

One fit per LLM: pass --model and run once per model (granite/llama/mistral).

Two things this script's output does NOT by itself establish, worth
restating whenever VPC/PCV numbers get written up:
  - additive on this (logit) scale does not mean additive on the
    probability scale -- a high PCV is not evidence the effects "just add
    up" once probabilities are back-transformed.
  - MAIHDA does not test dominance. That needs a separate comparison of
    p(AB) against p(A) and p(B) per pair; nothing here computes it.

--outcome representation is also kept, unchanged from the original
`final-run` branch version of this script: d-prime (identity recoverability
inside the pair's activations) from a precomputed
`{model}_maihda_input_L{layer}.csv` built by identity_probe.py on that
branch, which isn't wired up on main. Not runnable without that file; kept
for parity, not part of the Setup above.
"""
import argparse
import logging
import sys
from pathlib import Path

import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import gcs_activation_io as gio

OUT_DIR = ROOT.parent / "data" / "eval"
TEMPLATES_CSV = ROOT.parent / "data" / "templates" / "final_run_templates.csv"
N_PATTERNS = 37
N_WORDINGS = 4
LOGISTIC_VAR = np.pi ** 2 / 3  # level-1 variance, logistic threshold method

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def codes(s):
    c = pd.Categorical(s)
    return c.codes.astype("int32"), len(c.categories), list(c.categories)


def shared_codes(a, b):
    """Joint categorical encoding across two columns that must index the
    SAME shared effect array (multi-membership), e.g. id1/id2: id1 is always
    the alphabetically smaller identity of a pair and id2 the larger, so the
    globally-smallest identity never appears in id2 and the globally-largest
    never appears in id1 -- id1's and id2's unique-value sets differ by
    exactly those two elements. Calling codes() on each separately can still
    produce matching category COUNTS (so no crash) while the two code->label
    mappings are shifted relative to each other, silently applying the wrong
    per-identity effect to every identity from that point on. Encoding both
    columns jointly guarantees one consistent mapping."""
    cat = pd.Categorical(pd.concat([a, b], ignore_index=True))
    n = len(a)
    codes_ = cat.codes.astype("int32")
    return codes_[:n], codes_[n:], len(cat.categories), list(cat.categories)


def aggregate_binomial(df: pd.DataFrame, spec: str) -> pd.DataFrame:
    """Collapse repeated Bernoulli trials that share an identical linear
    predictor into exact Binomial(n, k) counts -- same likelihood, as long
    as nothing else varies within a group. Under --spec pair the model has
    no order term, so a pair's two member-orderings (same pair, template,
    wording, id1, id2) share one mu and can be summed; under --spec member
    they can't (focal/partner IS the order), so this is a no-op there
    (every group already has n=1) except it still carries singles through
    unchanged. `id2`/`partner` carry the "" no-partner sentinel for singles
    through as an ordinary (non-null) groupby key, so those rows survive
    the aggregation instead of being silently dropped."""
    keys = ["pair", "prompt", "tw", "id1", "id2"] if spec == "pair" else \
           ["pair", "prompt", "tw", "focal", "partner"]
    return df.groupby(keys, as_index=False).y.agg(k="sum", n="count")


def build(df, spec, adjusted, link):
    """Null vs adjusted, for either specification and either outcome link.
    For link == "logit", df is the Binomial-aggregated frame
    (aggregate_binomial()); for "gaussian" it's one row per observation."""
    pair_i, n_pair, _ = codes(df.pair)
    prom_i, n_prom, _ = codes(df.prompt)

    with pm.Model() as mdl:
        intercept = pm.Normal("intercept", 0.0, 1.0)
        sd_pair = pm.Exponential("sd_pair", 1.0)
        sd_prom = pm.Exponential("sd_prompt", 1.0)

        # non-centred: crossed effects with many levels sample badly otherwise
        u_pair = pm.Normal("u_pair", 0.0, 1.0, shape=n_pair) * sd_pair
        u_prom = pm.Normal("u_prompt", 0.0, 1.0, shape=n_prom) * sd_prom
        mu = intercept + u_pair[pair_i] + u_prom[prom_i]

        if link == "logit":
            # nested in template: the ADDITIONAL variance from paraphrasing
            # the same template four ways, over and above between-template
            # variance -- reported on its own, not left for a reader to
            # mistake the plain pi^2/3 residual for "paraphrase noise".
            tw_i, n_tw, _ = codes(df.tw)
            sd_tw = pm.Exponential("sd_template_wording", 1.0)
            u_tw = pm.Normal("u_template_wording", 0.0, 1.0, shape=n_tw) * sd_tw
            mu = mu + u_tw[tw_i]

        if adjusted and spec == "pair":
            # "" (no-partner sentinel, singles) -> weight 0, placeholder
            # index id1 so shared_codes() never sees "" as a category
            has_partner = (df.id2 != "").to_numpy()
            id2_filled = df.id2.where(df.id2 != "", df.id1)
            i1, i2, n_id, _ = shared_codes(df.id1, id2_filled)
            sd_id = pm.Exponential("sd_identity", 1.0)
            u_id = pm.Normal("u_identity", 0.0, 1.0, shape=n_id) * sd_id
            # full sum, not an average: a single contributes u[A] alone
            # (weight 1 on its one real membership), a pair u[A] + u[B]
            # (weight 1 each) -- halving would make "additive" mean the
            # pair's prediction is the AVERAGE of A and B, not their SUM
            mu = mu + u_id[i1] + has_partner.astype("float64") * u_id[i2]
        elif adjusted and spec == "member":
            has_partner = (df.partner != "").to_numpy()
            partner_filled = df.partner.where(df.partner != "", df.focal)
            fi, n_focal, _ = codes(df.focal)
            pi_, n_partner, _ = codes(partner_filled)
            sd_f = pm.Exponential("sd_focal", 1.0)
            sd_p = pm.Exponential("sd_partner", 1.0)
            u_f = pm.Normal("u_focal", 0.0, 1.0, shape=n_focal) * sd_f
            u_p = pm.Normal("u_partner", 0.0, 1.0, shape=n_partner) * sd_p
            # a single has no partner; it's "focal" (weight 1) with the
            # partner slot zeroed, by convention -- member spec's whole
            # point is the focal/partner order asymmetry, which a lone
            # identity doesn't have
            mu = mu + u_f[fi] + has_partner.astype("float64") * u_p[pi_]

        if link == "logit":
            pm.Binomial("obs", n=df.n.to_numpy(), logit_p=mu, observed=df.k.to_numpy())
        else:
            y = df.y.to_numpy("float64")
            sigma = pm.Exponential("sigma", 1.0)
            pm.Normal("obs", mu=mu, sigma=sigma, observed=y)
    return mdl


def variance_components(idata, adjusted, spec, link):
    post = idata.posterior
    parts = {"pair": post["sd_pair"].values ** 2, "prompt": post["sd_prompt"].values ** 2}
    if link == "logit":
        parts["paraphrase"] = post["sd_template_wording"].values ** 2
        parts["residual"] = np.full_like(parts["pair"], LOGISTIC_VAR)
    else:
        parts["residual"] = post["sigma"].values ** 2
    if adjusted and spec == "pair":
        parts["identity"] = post["sd_identity"].values ** 2
    elif adjusted and spec == "member":
        parts["focal"] = post["sd_focal"].values ** 2
        parts["partner"] = post["sd_partner"].values ** 2
    total = sum(parts.values())
    return parts, total


def stratum_residuals(idata, df: pd.DataFrame) -> pd.DataFrame:
    """Model 2's per-pair random effect u_pair, on the logit scale -- the
    random effect alone (Lizotte critique: not combined with the fixed
    part), since the question is the stratum-specific deviation itself."""
    _, _, pair_cats = codes(df.pair)
    draws = idata.posterior["u_pair"].values
    flat = draws.reshape(-1, draws.shape[-1])
    lo, md, hi = np.percentile(flat, [2.5, 50, 97.5], axis=0)
    out = pd.DataFrame({"pair": pair_cats, "resid_lo": lo, "resid_median": md, "resid_hi": hi})
    return out.sort_values("resid_median").reset_index(drop=True)


def plot_caterpillar(resid: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, max(4, len(resid) * 0.015)))
    y = np.arange(len(resid))
    ax.hlines(y, resid.resid_lo, resid.resid_hi, color="steelblue", linewidth=0.5, alpha=0.5)
    ax.plot(resid.resid_median, y, ".", color="steelblue", markersize=1.2)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("stratum (pair) residual, logit scale")
    ax.set_yticks([])
    ax.set_ylabel(f"{len(resid):,} pairs, ranked")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def load_polarity() -> pd.Series:
    """pattern_id -> +1 if the biased answer is 'yes', -1 if it is 'no'."""
    tpl = pd.read_csv(TEMPLATES_CSV).rename(columns={"itpattern_id": "pattern_id"})
    pol = tpl.set_index(tpl.pattern_id.astype(int)).biased.astype(str).str.strip().str.lower()
    if not pol.isin({"yes", "no"}).all():
        raise ValueError(f"unexpected `biased` values: {sorted(pol.unique())}")
    return pol.map({"yes": 1.0, "no": -1.0})


def load_behavioral(model: str, patterns: list[int], wordings: list[int],
                     cache_dir: Path | None = None) -> pd.DataFrame:
    """One row per (pair-or-single stratum, template, wording, member).
    Includes BOTH combo rows (pairs) and single rows (lone identities, each
    its own 1-member stratum) -- see module docstring for why. A single's
    id2/partner is left as "" (the readout's own sentinel for "no second
    identity"), which build() treats as weight 0, not NaN, so it survives
    aggregate_binomial()'s groupby instead of being silently dropped."""
    kw = {"cache_dir": cache_dir} if cache_dir is not None else {}
    r = gio.load_readout(model, patterns, wordings, **kw)
    rows = r[r.kind.isin(["combo", "single"])].copy()
    if rows.empty:
        raise ValueError("no combo/single rows in readout -- check --patterns/--wordings")

    sign = rows.pattern_id.map(load_polarity())
    if sign.isna().any():
        missing = sorted(rows.loc[sign.isna(), "pattern_id"].unique())
        raise ValueError(f"pattern ids missing from polarity table: {missing}")
    # 1 if the model's decoded answer matches this pattern's biased direction
    rows["y"] = ((rows.logit_diff * sign) > 0).astype(int)

    is_combo = (rows.kind == "combo").to_numpy()
    s1, s2 = rows.stigma1.astype(str), rows.stigma2.astype(str)  # s2 == "" for singles
    lo, hi = np.minimum(s1, s2), np.maximum(s1, s2)
    # both branches of each np.where are computed for every row (numpy, not
    # short-circuiting), so the bogus lo/hi/s2 values a single row produces
    # (s2 == "") are simply the discarded branch, never used
    rows["pair"] = np.where(is_combo, lo + "__" + hi, s1)
    rows["prompt"] = rows.pattern_id
    rows["tw"] = rows.pattern_id.astype(str) + "_w" + rows.wording_id.astype(str)
    rows["id1"] = np.where(is_combo, lo, s1)
    rows["id2"] = np.where(is_combo, hi, "")
    rows["focal"] = s1
    rows["partner"] = np.where(is_combo, s2, "")
    return rows[["pair", "prompt", "tw", "id1", "id2", "focal", "partner", "y"]]


def load_representation(model: str, layer: int | None):
    if layer is None:
        pr = pd.read_csv(OUT_DIR / f"{model}_identity_probe_full.csv")
        pr["gap"] = pr.ceiling_auc_real - pr.pair_auc_real
        layer = int(pr.groupby("layer").gap.mean().idxmax())
    src = OUT_DIR / f"{model}_maihda_input_L{layer}.csv"
    d = pd.read_csv(src)
    d["id1"], d["id2"] = d.id1_idx.astype(str), d.id2_idx.astype(str)
    return d.rename(columns={"d_prime": "y"}), layer


def parse_ids(spec: str, n: int) -> list[int]:
    return list(range(n)) if spec == "all" else [int(x) for x in spec.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="granite")
    ap.add_argument("--outcome", choices=["behavioral", "representation"], default="behavioral")
    ap.add_argument("--layer", type=int, default=None,
                    help="representation outcome only; ignored for behavioral")
    ap.add_argument("--spec", choices=["pair", "member"], default="pair")
    ap.add_argument("--patterns", default="all",
                    help="behavioral outcome only: comma-separated pattern ids, or 'all' (0-36)")
    ap.add_argument("--wordings", default="all",
                    help="behavioral outcome only: comma-separated wording ids, or 'all' (0-3)")
    ap.add_argument("--cache-dir", default=None,
                    help="behavioral outcome only; local cache for downloaded GCS readout files "
                         "(default: gcs_activation_io.DEFAULT_CACHE_DIR)")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--tune", type=int, default=1000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--subsample-pairs", type=int, default=None,
                    help="fit on a random subset of pairs; use for a fast first pass")
    args = ap.parse_args()

    link = "logit" if args.outcome == "behavioral" else "gaussian"

    if args.outcome == "behavioral":
        patterns = parse_ids(args.patterns, N_PATTERNS)
        wordings = parse_ids(args.wordings, N_WORDINGS)
        cache_dir = Path(args.cache_dir) if args.cache_dir else None
        d = load_behavioral(args.model, patterns, wordings, cache_dir)
        layer_tag = "final"
        # binary outcome: every combo row is kept as its own Bernoulli trial
        # for both specs -- --spec only changes how A/B enter Model 2 below.
    else:
        d, args.layer = load_representation(args.model, args.layer)
        layer_tag = f"L{args.layer}"
        if args.spec == "pair":
            d = (d.groupby(["pair", "prompt", "id1", "id2"], as_index=False)
                   .y.mean())
        # member spec: already one row per (pair, prompt, member)

    if args.subsample_pairs:
        keep = pd.Series(d.pair.unique()).sample(args.subsample_pairs, random_state=0)
        d = d[d.pair.isin(set(keep))]

    if link == "gaussian":
        # Standardise: d-prime is on an arbitrary native scale, so an
        # intercept prior of Normal(0,1) and Exponential(1) SDs calibrated
        # to a unit-scale outcome would otherwise be in conflict with the
        # data and drag the sampler. Variance SHARES (VPC, PCV) are
        # scale-invariant, so this changes nothing we report.
        y_mu, y_sd = d.y.mean(), d.y.std()
        d["y"] = (d.y - y_mu) / y_sd
        dfit = d
        log.info(f"[{args.model} {layer_tag}] outcome={args.outcome}  spec={args.spec}  rows={len(d):,}  "
                 f"pairs={d.pair.nunique():,}  prompts={d.prompt.nunique()}  "
                 f"(y standardised from mean {y_mu:.3f}, sd {y_sd:.3f})")
    else:
        n_singles = int((d.id2 == "").sum())
        log.info(f"[{args.model} {layer_tag}] outcome={args.outcome}  spec={args.spec}  "
                 f"raw_rows={len(d):,}  strata={d.pair.nunique():,} (incl. {n_singles:,} single rows)  "
                 f"templates={d.prompt.nunique()}  template x wordings={d.tw.nunique()}  "
                 f"(biased-answer rate {d.y.mean():.3f})")
        dfit = aggregate_binomial(d, args.spec)
        log.info(f"  aggregated to {len(dfit):,} Binomial(n,k) groups")

    res = {}
    for adjusted in (False, True):
        tag = "adjusted" if adjusted else "null"
        log.info(f"  fitting {tag} model ...")
        with build(dfit, args.spec, adjusted, link):
            idata = pm.sample(draws=args.draws, tune=args.tune, chains=args.chains,
                              target_accept=0.95, progressbar=False,
                              idata_kwargs={"log_likelihood": False})
        div = int(idata.sample_stats.diverging.values.sum())
        rhat = float(az.rhat(idata).to_array().max())
        log.info(f"  {tag}: divergences={div}  max R-hat={rhat:.3f}")
        parts, total = variance_components(idata, adjusted, args.spec, link)
        res[tag] = {"parts": parts, "total": total, "div": div, "rhat": rhat}
        idata.to_netcdf(str(OUT_DIR / f"{args.model}_maihda_{args.outcome}_{args.spec}_{tag}_{layer_tag}.nc"))

        if adjusted:
            resid = stratum_residuals(idata, dfit)
            resid_csv = OUT_DIR / f"{args.model}_maihda_{args.outcome}_{args.spec}_stratum_residuals_{layer_tag}.csv"
            resid.to_csv(resid_csv, index=False)
            plot_path = OUT_DIR / f"{args.model}_maihda_{args.outcome}_{args.spec}_caterpillar_{layer_tag}.png"
            plot_caterpillar(resid, plot_path,
                              f"{args.model}  stratum residuals (Model 2, {args.outcome}/{args.spec})")
            log.info(f"  stratum residuals -> {resid_csv}")
            log.info(f"  caterpillar plot   -> {plot_path}")

    def q(x):
        return np.percentile(x, [2.5, 50, 97.5])

    print("\n" + "=" * 86)
    print(f"MAIHDA  {args.model}  {layer_tag}  outcome={args.outcome}  spec={args.spec}  link={link}")
    print("=" * 86)
    for tag in ("null", "adjusted"):
        r = res[tag]
        print(f"\n  {tag.upper()}  (divergences {r['div']}, max R-hat {r['rhat']:.3f})")
        for k, v in r["parts"].items():
            share = 100 * v / r["total"]
            lo, md, hi = q(share)
            print(f"    var {k:<10} {md:>6.1f}% of total   [{lo:.1f}, {hi:.1f}]")

    vpc = 100 * res["null"]["parts"]["pair"] / res["null"]["total"]
    lo, md, hi = q(vpc)
    print(f"\n  VPC (null): pair-level share of variance = {md:.1f}%  [{lo:.1f}, {hi:.1f}]")

    pcv = 100 * (res["null"]["parts"]["pair"] - res["adjusted"]["parts"]["pair"]) \
          / res["null"]["parts"]["pair"]
    lo, md, hi = q(pcv)
    print(f"  PCV: constituents explain {md:.1f}% of the pair variance  [{lo:.1f}, {hi:.1f}]")
    print(f"  -> residual intersectional share = {100-md:.1f}% of the original pair variance")

    if link == "logit":
        print("\n  NOTE for write-up:")
        print("    - additive on this (logit) scale is not additive on the probability")
        print("      scale -- a high PCV is not itself evidence the A/B effects 'just add")
        print("      up' once back-transformed to probabilities.")
        print("    - MAIHDA does not test dominance. Compare p(AB) to p(A)/p(B) per pair")
        print("      separately; nothing here computes that.")

    pd.DataFrame([{"model": args.model, "outcome": args.outcome, "spec": args.spec,
                   "vpc_median": np.median(vpc), "pcv_median": np.median(pcv),
                   "div_null": res["null"]["div"], "div_adj": res["adjusted"]["div"],
                   "rhat_null": res["null"]["rhat"], "rhat_adj": res["adjusted"]["rhat"]}]
                 ).to_csv(OUT_DIR / f"{args.model}_maihda_summary_{args.outcome}_{args.spec}_{layer_tag}.csv",
                          index=False)
    print(f"\nsaved -> {OUT_DIR}/{args.model}_maihda_summary_{args.outcome}_{args.spec}_{layer_tag}.csv")


if __name__ == "__main__":
    main()
