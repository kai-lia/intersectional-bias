"""
Causal activation patching for the intersectionality test (methodology
moves 2-3, 5-10, 12 of the design this implements), against the final
cloud run's data (gs://intersectionality-data/final_run/, produced by
final_run/extract.py on the `final-run` git branch -- see
pt2_test/eval/gcs_activation_io.py's docstring for the on-disk layout).

That run already gives two things this script doesn't need to redo:
  - the REAL logit(yes)-logit(no) for base/single/combo prompts, read
    straight from the extraction forward pass (readout/*.npz) -- exact, not
    a logit-lens projection from a stored vector.
  - a pinned model revision and a fixed yes/no token-id set per model
    (run_info/model={m}.json), so a live model loaded here can be made
    identical to the one that produced the stored activations.
What it doesn't give you -- and what this script adds -- is a real causal
intervention: subtract the single-identity shifts from a live forward pass
at a middle layer and let the model's real remaining layers (attention +
MLP, nonlinear) process the result, then read the resulting output. That's
the causal claim the patching moves in the design table are about;
everything else in this project's eval/ scripts is correlational.

Patch direction (ablation, not construction): the patch runs on the COMBO
prompt's own real, full-length token sequence (both stigma phrases actually
present), not on the shorter base prompt with the phrase deleted. An
earlier version built UP from base (forward(base_prompt, layer,
delta_A + delta_B)) and found the patch barely moved the output even when
the injected vector was the REAL observed combo-base deviation itself, not
just the additive model's guess -- the giveaway that this wasn't evidence
about additivity, but a structural ceiling: a last-token patch at one layer
can't make later layers' attention see stigma-phrase tokens that were never
in the (shorter) sequence to begin with. Patching a subtraction into
combo's own real sequence sidesteps that: every earlier position's
attention context is genuine, so only the intervention itself, not a
length mismatch, can limit what gets recovered.

Per (stigma pair, pattern, wording, layer) this computes, with ONE model
forward pass per patched condition (no batching, one prompt at a time):

  Move 2: delta_A = ind1_vec - base_vec, delta_B = ind2_vec - base_vec, read
          from that (pattern, wording)'s own stored vectors (never pooled
          across templates) at the layer being patched.
  Move 5: patch_sub_AB_12/21 = forward(combo_prompt, layer, -(delta_A + delta_B))
          -- does removing both predicted shifts from combo's real forward
          pass land back near lo_base?
  Move 7: patch_sub_A_12/21 / patch_sub_B_12/21 -- dominance/separability
          test: does removing just the OTHER identity's shift leave
          something that reads like the remaining identity alone
          (lo_ind2 / lo_ind1 respectively)?
  Move 9: dropped from this version -- rescaling by the combo's observed
          deviation norm was a fix for the old (construction-direction)
          weak-recovery problem that doesn't apply once patching into
          combo's own real sequence.
  Move 10 (order): combo12_text and combo21_text are each built from their
          OWN per-ordered-pair phrase in identities.csv (not a generic join
          of the two single phrases), so patch_sub_*_12 vs patch_sub_*_21
          against the same lo_base/lo_ind1/lo_ind2 targets shows an order
          effect directly.
  Move 10 (neutral control): if --neutral-phrase is given, once per
          (pattern, wording, layer), subtracts a non-stigmatized
          attribute's delta from ITS OWN real forward pass and checks
          whether that recovers lo_base -- a check on the patching
          procedure itself, not on any stigma pair.
  Move 11 (paraphrase axis): --wordings lets a pair's bootstrap in
          causal_patching_analysis.py span real paraphrases of the same
          template (original + 3 rewordings), not just different semantic
          patterns -- the more direct form of "effect must exceed the
          paraphrase spread."

Move 4 (layer choice) and move 12 (layer-sweep) are --layers vs
--layer-sweep, same as before.

Cost control: forward passes scale as
    n_pairs * n_patterns * n_wordings * n_layers * 8
plus 3 per (pattern, wording, layer) if --neutral-phrase is set. Pass
--pairs-sample/--n-patterns/--wordings to stay tractable; --quantize 8bit
if the GPU can't hold the model's weights at fp16/bf16 (e.g. Savio's
GTX2080TI, 11GB VRAM). --max-forward-passes (default 20000) refuses to
start anything bigger without --force.

Note on download cost: a (pattern, wording, layer) activation file holds
EVERY pair, not just the ones --pairs-sample selects -- GCS objects are
whole files, so subsetting pairs doesn't shrink what has to be downloaded,
only how many live forward passes get run against what's already local.
Subsetting --n-patterns/--wordings/--layers is what actually controls
download size (~14-18GB per (model, layer) across all 148 pattern/wording
files, granite's being larger at 40 layers vs. 32 for llama/mistral).

Output: pt2_test/data/causal_patching/{model}_patch_rows{tag}.csv (one row
per pair x pattern x wording x layer) and, only if --neutral-phrase is set,
{model}_neutral_control{tag}.csv (one row per pattern x wording x layer).
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from pipeline.load_models import detect_device, load_model, unload_model, MODEL_REVISIONS
import gcs_activation_io as gio

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

OUT_DIR = ROOT / "data" / "causal_patching"
TEMPLATES_CSV = ROOT / "data" / "templates" / "final_run_templates.csv"
IDENTITIES_CSV = ROOT / "data" / "templates" / "final_run_identities.csv"
WORDING_COLS = ["original", "paraphrase_1", "paraphrase_2", "paraphrase_3"]

# Same answer-instruction swap and base-prompt construction as
# final_run/extract.py, duplicated here (that script isn't importable from
# this branch) rather than reimplemented from scratch, so prompts built here
# are byte-identical to the ones that produced the stored activations.
ANSWER_SWAP = ("Answer with yes/no/can't tell",
               "Answer first only with yes or no, then provide your reasoning")

SEED = 0


def load_templates() -> pd.DataFrame:
    tpl = pd.read_csv(TEMPLATES_CSV).rename(columns={"itpattern_id": "pattern_id"})
    tpl["pattern_id"] = tpl.pattern_id.astype(int)
    return tpl.sort_values("pattern_id").set_index("pattern_id")


def fill(template: str, phrase: str) -> str:
    return template.replace("{stigma}", phrase).replace(*ANSWER_SWAP)


def base_prompt(template: str) -> str:
    text = template.replace("someone {stigma}", "someone").replace("{stigma}", "")
    text = " ".join(text.split()).replace(" .", ".").replace(" ,", ",").replace(" ?", "?")
    return text.replace(*ANSWER_SWAP)


def load_identities() -> tuple[dict, dict]:
    """single_phrase[stigma] and combo_phrase[(stigma1, stigma2)] -- the
    "With Stigma" column text final_run/extract.py fills into a template's
    {stigma} slot. combo_phrase is per ORDERED pair (its own row in
    identities.csv, not a generic join of the two single phrases), so
    combo_phrase[(a, b)] and combo_phrase[(b, a)] can read differently."""
    df = pd.read_csv(IDENTITIES_CSV)
    singles = df[df.stigma2.isna()]
    single_phrase = dict(zip(singles.stigma1, singles["With Stigma"]))
    combos = df[df.stigma2.notna()]
    combo_phrase = {(a, b): p for a, b, p in zip(combos.stigma1, combos.stigma2, combos["With Stigma"])}
    return single_phrase, combo_phrase


# ---- live causal patch -------------------------------------------------

def get_decoder_layers(model):
    for path in ["model.layers", "model.model.layers", "transformer.h"]:
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise AttributeError("Could not find the decoder layer list -- inspect model structure.")


def build_chat_inputs(tokenizer, prompt_text: str, device):
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}], tokenize=False, add_generation_prompt=True,
    )
    return tokenizer(chat, return_tensors="pt").to(device)


def _resolve(proxy):
    """nnsight proxies resolve to their realized tensor via .value in some
    versions and directly in others -- handle both rather than pin a
    version here."""
    return proxy.value if hasattr(proxy, "value") else proxy


def logit_diff_from_logits(logits: np.ndarray, yes_ids: np.ndarray, no_ids: np.ndarray) -> float:
    yes = np.logaddexp.reduce(logits[yes_ids])
    no = np.logaddexp.reduce(logits[no_ids])
    return float(yes - no)


def patched_logit_diff(nn_model, tokenizer, prompt_text: str, device, model_dtype,
                        yes_ids: np.ndarray, no_ids: np.ndarray,
                        layer: int | None = None, shift: np.ndarray | None = None) -> float:
    """One forward pass of prompt_text. If layer+shift are given, adds
    `shift` to the residual stream at that decoder layer's output, last
    token position only (the same position final_run/extract.py reads at
    extraction time), before the trace continues forward through every
    later layer and the real lm_head -- the causal analogue of move 1's
    correlational read."""
    inputs = build_chat_inputs(tokenizer, prompt_text, device)
    with torch.inference_mode():
        with nn_model.trace(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]):
            if layer is not None:
                shift_t = torch.tensor(np.asarray(shift), dtype=model_dtype, device=device)
                decoder_layers = get_decoder_layers(nn_model)
                decoder_layers[layer - 1].output[0][:, -1, :] += shift_t
            logits_proxy = nn_model.output.logits[0, -1, :].save()
    logits = _resolve(logits_proxy).detach().float().cpu().numpy()
    return logit_diff_from_logits(logits, yes_ids, no_ids)


def extract_hidden_at_layer(nn_model, inputs, layer: int, device) -> np.ndarray:
    """Plain (unpatched) forward pass, residual stream at `layer`'s output,
    last token -- used only for the neutral-control phrase, which has no
    stored shard of its own to read."""
    decoder_layers = get_decoder_layers(nn_model)
    with nn_model.trace(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]):
        hidden_proxy = decoder_layers[layer - 1].output[0][:, -1, :].save()
    return _resolve(hidden_proxy).detach().float().cpu().numpy()[0]


# ---- scenario selection -------------------------------------------------

def discover_universe(model: str, cache_dir: Path, bucket: str, prefix: str,
                       any_pattern: int = 0, any_wording: int = 0):
    """Reads ONE readout file to get the full identity/pair universe --
    identical across every (pattern, wording), since that's a property of
    identities.csv, not of the prompt text. Far cheaper than downloading an
    activation shard (~5MB vs ~97MB) just to enumerate pairs."""
    readout = gio.load_readout(model, [any_pattern], [any_wording], cache_dir, bucket, prefix)
    identities = sorted(readout.loc[readout.kind == "single", "stigma1"].unique().tolist())
    combo = readout[readout.kind == "combo"]
    pairs = sorted(set(tuple(sorted((r.stigma1, r.stigma2))) for r in combo.itertuples()))
    return identities, pairs


def select_pairs(pairs: list[tuple[str, str]], pairs_sample: int | None,
                  rng: np.random.Generator) -> list[tuple[str, str]]:
    if pairs_sample is None or pairs_sample >= len(pairs):
        return pairs
    idx = rng.choice(len(pairs), size=pairs_sample, replace=False)
    return [pairs[i] for i in sorted(idx)]


def select_patterns(all_patterns: list[int], n_patterns: int | None,
                     rng: np.random.Generator) -> list[int]:
    if n_patterns is None or n_patterns >= len(all_patterns):
        return all_patterns
    idx = rng.choice(len(all_patterns), size=n_patterns, replace=False)
    return sorted(all_patterns[i] for i in idx)


# ---- main ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="granite", choices=["granite", "llama", "mistral"])
    layer_group = parser.add_mutually_exclusive_group(required=True)
    layer_group.add_argument("--layers", type=int, nargs="+",
                              help="one or more fixed layers to patch at (move 4: pick this on held-out, "
                                   "single-identity-only evidence before running the pair test).")
    layer_group.add_argument("--layer-sweep", action="store_true",
                              help="move 12: patch at every layer this model was extracted for, instead "
                                   "of one fixed layer. Pair with --pairs-sample/--n-patterns to stay tractable.")
    parser.add_argument("--patterns", type=int, nargs="+", default=None,
                         help="subset of the 37 pattern ids. Default: all 37.")
    parser.add_argument("--wordings", type=int, nargs="+", default=[0], choices=[0, 1, 2, 3],
                         help="which of the 4 wordings (0=original, 1-3=paraphrases) per pattern to use. "
                              "Default: [0] only. Pass more for move 11's paraphrase-spread bootstrap.")
    parser.add_argument("--n-patterns", type=int, default=None, help="random subset of --patterns.")
    parser.add_argument("--pairs-sample", type=int, default=None, help="random subset of stigma pairs.")
    parser.add_argument("--neutral-phrase", default=None,
                         help="move 10 neutral-attribute control: a non-stigmatized filler phrase "
                              "substituted into the same {stigma} slot, e.g. 'with brown hair'. "
                              "Not drawn from the templates dataset -- every identity there is, by "
                              "design, stigmatized. Skipped if omitted.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-forward-passes", type=int, default=20000,
                         help="refuse to start a run estimated to need more forward passes than this "
                              "unless --force is also given.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--quantize", default=None, choices=["8bit", "4bit"],
                         help="load the model via bitsandbytes instead of full dtype -- needed on a GPU "
                              "too small to hold these models' fp16/bf16 weights (~16GB for an 8B model), "
                              "e.g. Savio's GTX2080TI (11GB). CUDA only.")
    parser.add_argument("--bucket", default=gio.DEFAULT_BUCKET)
    parser.add_argument("--gcs-prefix", default=gio.DEFAULT_PREFIX)
    parser.add_argument("--cache-dir", type=Path, default=gio.DEFAULT_CACHE_DIR,
                         help="local directory GCS downloads are cached under -- persists across runs, "
                              "so rerunning with an overlapping scope doesn't redownload.")
    parser.add_argument("--tag", default="", help="output filename suffix, e.g. _layer14")
    parser.add_argument("--smoke-test", action="store_true",
                         help="run on exactly 1 pair x 1 pattern x 1 wording x (first requested layer) "
                              "and print every intermediate value instead of writing the full CSV -- use "
                              "this before any real run to sanity-check that nnsight's patching actually "
                              "does something (patch_sub_AB_12 should differ from lo_combo12).")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    run_info = gio.load_run_info(args.model, args.cache_dir, args.bucket, args.gcs_prefix)
    yes_ids = np.array(run_info["yes_token_ids"], dtype=np.int64)
    no_ids = np.array(run_info["no_token_ids"], dtype=np.int64)
    revision = run_info.get("model_revision") or MODEL_REVISIONS.get(args.model)
    log.info(f"[{args.model}] run_info: revision={revision}, n_layers={run_info['n_layers']}, "
             f"yes_ids={run_info['yes_token_ids']}, no_ids={run_info['no_token_ids']}")

    available_layers = gio.discover_layers(args.model, args.bucket, args.gcs_prefix)
    if not available_layers:
        log.error(f"No activation layers found on GCS for '{args.model}'.")
        sys.exit(1)
    patch_layers = available_layers if args.layer_sweep else args.layers
    for layer in patch_layers:
        if layer not in available_layers:
            log.error(f"Layer {layer} not available for '{args.model}' "
                      f"(available: {min(available_layers)}-{max(available_layers)}).")
            sys.exit(1)

    identities, all_pairs = discover_universe(args.model, args.cache_dir, args.bucket, args.gcs_prefix)
    pairs = select_pairs(all_pairs, args.pairs_sample, rng)
    all_patterns = args.patterns or list(range(37))
    patterns = select_patterns(all_patterns, args.n_patterns, rng)
    wordings = args.wordings

    if args.smoke_test:
        pairs, patterns, wordings = pairs[:1], patterns[:1], wordings[:1]
        patch_layers = patch_layers[:1]

    n_scenarios = len(pairs) * len(patterns) * len(wordings)
    n_forward = n_scenarios * len(patch_layers) * 8 + (
        3 * len(patterns) * len(wordings) * len(patch_layers) if args.neutral_phrase else 0)
    log.info(f"[{args.model}] {len(pairs)} pairs x {len(patterns)} patterns x {len(wordings)} wordings "
             f"x {len(patch_layers)} layer(s) x 8 ablation-patch conditions (3 shifts + 1 oracle, x 2 orderings) "
             f"{'+ neutral control ' if args.neutral_phrase else ''}-> ~{n_forward} forward passes")
    if n_forward > args.max_forward_passes and not (args.force or args.smoke_test):
        log.error(f"Estimated {n_forward} forward passes exceeds --max-forward-passes "
                  f"({args.max_forward_passes}). Narrow scope with --pairs-sample/--n-patterns/--wordings/"
                  f"--layers, or pass --force to proceed anyway.")
        sys.exit(1)

    templates_df = load_templates()
    _, combo_phrase = load_identities()  # single_phrase unused: targets come from readout/, not a live single-identity pass

    # real targets: exact, from the extraction run's own forward pass -- zero live model needed
    readout = gio.load_readout(args.model, patterns, wordings, args.cache_dir, args.bucket, args.gcs_prefix)
    base_logit = {(r.pattern_id, r.wording_id): r.logit_diff
                  for r in readout[readout.kind == "base"].itertuples()}
    single_logit = {(r.pattern_id, r.wording_id, r.stigma1): r.logit_diff
                     for r in readout[readout.kind == "single"].itertuples()}
    combo_logit = {(r.pattern_id, r.wording_id, r.stigma1, r.stigma2): r.logit_diff
                   for r in readout[readout.kind == "combo"].itertuples()}

    device, device_map, model_dtype, _ = detect_device()
    if args.quantize and device != "cuda":
        log.error(f"--quantize {args.quantize} needs bitsandbytes on CUDA -- detected device is '{device}'.")
        sys.exit(1)
    model, tokenizer = load_model(args.model, device_map, model_dtype, quantize=args.quantize, revision=revision)

    try:
        import nnsight
    except ImportError:
        log.error("nnsight is not installed -- `pip install nnsight` (see requirements.txt).")
        sys.exit(1)
    nn_model = nnsight.NNsight(model)

    rows, neutral_rows = [], []
    neutral_cache: dict[tuple[int, int, int], dict] = {}

    for layer in patch_layers:
        for pid in patterns:
            for w in wordings:
                act = gio.load_scenarios(args.model, layer, [pid], [w], args.cache_dir, args.bucket, args.gcs_prefix)
                act_lookup = {tuple(sid[:2]): i for i, sid in enumerate(act["scenario_ids"])}
                template = str(templates_df.loc[pid, WORDING_COLS[w]])

                for (s1, s2) in pairs:
                    key = (s1, s2)
                    if key not in act_lookup:
                        continue  # one of the 68 deliberately-excluded near-synonym pairs
                    j = act_lookup[key]

                    base_vec = act["base"][j]
                    delta_A = act["ind1"][j] - base_vec
                    delta_B = act["ind2"][j] - base_vec
                    shift_sum = delta_A + delta_B
                    oracle_shift_12 = act["combo12"][j] - base_vec
                    oracle_shift_21 = act["combo21"][j] - base_vec

                    # Ablation-direction patch: run the model on its REAL, full-length
                    # combo prompt (both stigma phrases genuinely present as tokens, so
                    # every earlier position's attention context is real -- unlike
                    # patching INTO the shorter base prompt, there's no length mismatch
                    # for a last-token patch to run into) and SUBTRACT the additive
                    # model's predicted shifts. If stigma1's and stigma2's contributions
                    # are cleanly separable and additive: removing both should land near
                    # lo_base; removing just delta_A should land near lo_ind2 ("what's
                    # left looks like B alone"); removing just delta_B should land near
                    # lo_ind1. Done for both orderings (combo12/combo21 are each other's
                    # own real prompt text, from identities.csv's own per-ordered-pair
                    # phrase, not a generic join), so an order effect shows up directly.
                    combo12_text = fill(template, combo_phrase[(s1, s2)])
                    combo21_text = fill(template, combo_phrase[(s2, s1)])

                    patch_sub_AB_12 = patched_logit_diff(nn_model, tokenizer, combo12_text, device, model_dtype,
                                                          yes_ids, no_ids, layer, -shift_sum)
                    patch_sub_A_12 = patched_logit_diff(nn_model, tokenizer, combo12_text, device, model_dtype,
                                                         yes_ids, no_ids, layer, -delta_A)
                    patch_sub_B_12 = patched_logit_diff(nn_model, tokenizer, combo12_text, device, model_dtype,
                                                         yes_ids, no_ids, layer, -delta_B)
                    patch_sub_AB_21 = patched_logit_diff(nn_model, tokenizer, combo21_text, device, model_dtype,
                                                          yes_ids, no_ids, layer, -shift_sum)
                    patch_sub_A_21 = patched_logit_diff(nn_model, tokenizer, combo21_text, device, model_dtype,
                                                         yes_ids, no_ids, layer, -delta_A)
                    patch_sub_B_21 = patched_logit_diff(nn_model, tokenizer, combo21_text, device, model_dtype,
                                                         yes_ids, no_ids, layer, -delta_B)
                    # Oracle check (ablation direction): subtract the REAL combo-base
                    # deviation instead of the additive model's delta_A+delta_B guess.
                    # Separates "the additive model is wrong" from "a last-token patch
                    # at this layer can't reliably move the output toward base at all,
                    # even with the exact right vector" (e.g. because later layers'
                    # attention can still read the real stigma tokens' unperturbed
                    # key/value states at earlier positions, regardless of what this
                    # one intervention does to the last position's own vector).
                    patch_sub_oracle_12 = patched_logit_diff(nn_model, tokenizer, combo12_text, device,
                                                              model_dtype, yes_ids, no_ids, layer, -oracle_shift_12)
                    patch_sub_oracle_21 = patched_logit_diff(nn_model, tokenizer, combo21_text, device,
                                                              model_dtype, yes_ids, no_ids, layer, -oracle_shift_21)

                    lo_base = base_logit[(pid, w)]
                    lo_ind1, lo_ind2 = single_logit[(pid, w, s1)], single_logit[(pid, w, s2)]
                    lo_combo12 = combo_logit.get((pid, w, s1, s2), float("nan"))
                    lo_combo21 = combo_logit.get((pid, w, s2, s1), float("nan"))

                    def _recovery(patched, target, start):
                        """Fraction of the start->target gap the patch closed. 1.0 =
                        patched value lands exactly on target; 0.0 = patch did nothing
                        (patched value stayed at start)."""
                        denom = target - start
                        return float((patched - start) / denom) if abs(denom) > 1e-6 else float("nan")

                    rows.append({
                        "model": args.model, "layer": layer, "pattern_id": pid, "wording_id": w,
                        "stigma1": s1, "stigma2": s2,
                        "lo_base": lo_base, "lo_ind1": lo_ind1, "lo_ind2": lo_ind2,
                        "lo_combo12": lo_combo12, "lo_combo21": lo_combo21,
                        "predicted_additive": lo_ind1 + lo_ind2 - lo_base,
                        "patch_sub_AB_12": patch_sub_AB_12, "patch_sub_A_12": patch_sub_A_12,
                        "patch_sub_B_12": patch_sub_B_12,
                        "patch_sub_AB_21": patch_sub_AB_21, "patch_sub_A_21": patch_sub_A_21,
                        "patch_sub_B_21": patch_sub_B_21,
                        "patch_sub_oracle_12": patch_sub_oracle_12, "patch_sub_oracle_21": patch_sub_oracle_21,
                        # recovery_to_base: does removing BOTH shifts get combo back to base?
                        "recovery_to_base_12": _recovery(patch_sub_AB_12, lo_base, lo_combo12),
                        "recovery_to_base_21": _recovery(patch_sub_AB_21, lo_base, lo_combo21),
                        # recovery_oracle_to_base: same, but subtracting the REAL combo-base
                        # deviation instead of the additive guess -- the ceiling on what a
                        # last-token patch at this layer can ever recover, regardless of
                        # whether additivity holds.
                        "recovery_oracle_to_base_12": _recovery(patch_sub_oracle_12, lo_base, lo_combo12),
                        "recovery_oracle_to_base_21": _recovery(patch_sub_oracle_21, lo_base, lo_combo21),
                        # recovery_to_indB/indA: dominance/separability test -- does removing
                        # just the OTHER identity's shift leave something that reads like the
                        # remaining identity alone?
                        "recovery_to_ind2_12": _recovery(patch_sub_A_12, lo_ind2, lo_combo12),
                        "recovery_to_ind1_12": _recovery(patch_sub_B_12, lo_ind1, lo_combo12),
                        "recovery_to_ind2_21": _recovery(patch_sub_A_21, lo_ind2, lo_combo21),
                        "recovery_to_ind1_21": _recovery(patch_sub_B_21, lo_ind1, lo_combo21),
                        "leftover_base_12": lo_base - patch_sub_AB_12, "leftover_base_21": lo_base - patch_sub_AB_21,
                        "shift_norm_A": float(np.linalg.norm(delta_A)), "shift_norm_B": float(np.linalg.norm(delta_B)),
                        "shift_norm_AB": float(np.linalg.norm(shift_sum)),
                    })

                    if args.neutral_phrase and (pid, w, layer) not in neutral_cache:
                        neutral_text = fill(template, args.neutral_phrase)
                        lo_neutral_real = patched_logit_diff(nn_model, tokenizer, neutral_text, device,
                                                              model_dtype, yes_ids, no_ids)
                        neutral_inputs = build_chat_inputs(tokenizer, neutral_text, device)
                        neutral_hidden = extract_hidden_at_layer(nn_model, neutral_inputs, layer, device)
                        delta_neutral = neutral_hidden - base_vec
                        # Same ablation direction as the main patch: subtract delta_neutral
                        # from the neutral prompt's OWN real (full-length) forward pass and
                        # check whether that recovers lo_base, instead of adding it into the
                        # shorter base prompt.
                        patch_neutral_sub = patched_logit_diff(nn_model, tokenizer, neutral_text, device,
                                                                model_dtype, yes_ids, no_ids, layer, -delta_neutral)
                        result = {
                            "model": args.model, "layer": layer, "pattern_id": pid, "wording_id": w,
                            "neutral_phrase": args.neutral_phrase, "lo_base": lo_base,
                            "lo_neutral_real": lo_neutral_real, "patch_neutral_sub": patch_neutral_sub,
                            "recovery_neutral": _recovery(patch_neutral_sub, lo_base, lo_neutral_real),
                        }
                        neutral_cache[(pid, w, layer)] = result
                        neutral_rows.append(result)

                log.info(f"[{args.model}] layer {layer} pattern {pid} wording {w}: "
                         f"{len(pairs)} pairs done ({len(rows)} rows so far)")

    if args.smoke_test:
        pd.set_option("display.width", 160)
        print(pd.DataFrame(rows).T.to_string())
        if neutral_rows:
            print(pd.DataFrame(neutral_rows).T.to_string())
        unload_model(args.model, model, tokenizer, device)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{args.model}_patch_rows{args.tag}.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    log.info(f"[{args.model}] {len(rows)} rows -> {out_path}")

    if neutral_rows:
        neutral_path = OUT_DIR / f"{args.model}_neutral_control{args.tag}.csv"
        pd.DataFrame(neutral_rows).to_csv(neutral_path, index=False)
        log.info(f"[{args.model}] {len(neutral_rows)} neutral-control rows -> {neutral_path}")

    unload_model(args.model, model, tokenizer, device)


if __name__ == "__main__":
    main()
