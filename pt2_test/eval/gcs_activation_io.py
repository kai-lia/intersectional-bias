"""
Loader for the final cloud run's Hive-style GCS layout -- the loader
final_run/PLAN.md's Phase 6 flags as an unfinished TODO ("write one for the
new layout, modeled on activation_io.py, with a local cache"). activation_io.py
itself still only knows the OLD flat `{model}_pattern{N}_layer{L}.npz`
convention (random_sample_activations.py's output, on the now-gone Mac
Studio); this reads the NEW layout final_run/extract.py actually wrote,
currently sitting at gs://intersectionality-data/final_run/:

    activations/model={m}/layer={LL}/p{PP}_w{W}.npz
        singles_vec (111,d), singles_stigma, base_vec (1,d),
        combo_vec (12142,d), combo_stigma1/2 -- same keys activation_io.py's
        load_scenarios() expects, just one file per (pattern, wording, layer)
        instead of per (pattern, layer), and reached via gs:// not a local
        flat directory.
    readout/model={m}/p{PP}_w{W}.npz
        the REAL logit(yes)-logit(no) for every row in [base, singles...,
        combos...] order, from the actual extraction forward pass -- p_yes/
        p_no are already summed over the same multi-token yes/no variants
        logit_lens.py's logsumexp trick approximates from stored vectors, so
        log(p_yes) - log(p_no) here is the exact real output, not a
        linear-projection estimate (log_softmax's normalizer cancels: for
        p_yes = sum_j softmax(logit_j), log(p_yes) - log(p_no) ==
        logsumexp(yes logits) - logsumexp(no logits), the same quantity
        logit_lens.py computes, just measured by the live model instead of
        projected from a stored vector).
    run_info/model={m}.json
        model_revision (pin causal_patching.py's live model to this, or its
        patched forward pass isn't reproducing the same network that
        produced the stored activations) and yes_token_ids/no_token_ids
        (use these instead of re-deriving variants locally, so the patched
        run's logit-diff and the real readout's logit-diff are counted the
        same way).

Every download is cached locally (existence-checked, not re-fetched) under
--cache-dir, default pt2_test/data/final_run_cache/ -- callers ask for
exactly the (model, layer, pattern, wording) combinations they need, so a
single-layer run never touches the other ~39/model layers (the full bucket
is ~1.55 TB; one layer for one model is only a few GB).

Needs `google-cloud-storage` (not the gsutil/gcloud CLI -- this runs on
compute nodes, e.g. Savio, that likely don't have the Cloud SDK installed,
only whatever's pip-installed in the job's conda env) and a project with
read access to the bucket, via Application Default Credentials
(GOOGLE_APPLICATION_CREDENTIALS pointing at a service-account key, since a
headless cluster node can't do the interactive `gcloud auth login` browser
flow).
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

DEFAULT_BUCKET = "intersectionality-data"
DEFAULT_PREFIX = "final_run"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "final_run_cache"

_client = None


def _gcs_client():
    global _client
    if _client is None:
        from google.cloud import storage
        _client = storage.Client()
    return _client


def _bucket(bucket_name: str):
    return _gcs_client().bucket(bucket_name)


def _download(bucket_name: str, prefix: str, rel_path: str, cache_dir: Path) -> Path:
    """rel_path is relative to gs://{bucket_name}/{prefix}/, e.g.
    'activations/model=granite/layer=14/p00_w0.npz'. Skips the network call
    entirely if the file is already cached -- GCS objects under this prefix
    are only ever written once, complete (final_run/extract.py uploads via
    atomic_savez + a separate .done marker), so existence alone is a safe
    cache-hit check, no checksum needed."""
    local_path = cache_dir / rel_path
    if local_path.exists():
        return local_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    blob = _bucket(bucket_name).blob(f"{prefix}/{rel_path}")
    tmp_path = local_path.with_name(local_path.name + ".tmp")
    blob.download_to_filename(str(tmp_path))
    tmp_path.rename(local_path)
    log.info(f"downloaded gs://{bucket_name}/{prefix}/{rel_path} -> {local_path}")
    return local_path


def load_run_info(model: str, cache_dir: Path = DEFAULT_CACHE_DIR,
                   bucket: str = DEFAULT_BUCKET, prefix: str = DEFAULT_PREFIX) -> dict:
    path = _download(bucket, prefix, f"run_info/model={model}.json", cache_dir)
    return json.loads(path.read_text())


def discover_layers(model: str, bucket: str = DEFAULT_BUCKET, prefix: str = DEFAULT_PREFIX) -> list[int]:
    """Lists layer directories directly from GCS (cheap -- this is a listing
    call, not a download) rather than from the local cache, since the cache
    may not have every layer yet."""
    client = _gcs_client()
    blobs = client.list_blobs(bucket, prefix=f"{prefix}/activations/model={model}/", delimiter="/")
    list(blobs)  # iterate to populate .prefixes (google-cloud-storage quirk)
    layers = []
    for p in blobs.prefixes:
        # p like 'final_run/activations/model=granite/layer=14/'
        tail = p.rstrip("/").rsplit("layer=", 1)[-1]
        layers.append(int(tail))
    return sorted(layers)


def load_scenarios(model: str, layer: int, patterns: list[int], wordings: list[int],
                    cache_dir: Path = DEFAULT_CACHE_DIR,
                    bucket: str = DEFAULT_BUCKET, prefix: str = DEFAULT_PREFIX) -> dict:
    """Same wide-row shape activation_io.load_scenarios() returns (ind1,
    ind2, combo12, combo21, base), but scenario_ids rows are (s1, s2,
    pattern_id, wording_id) 4-tuples -- the wording axis didn't exist in the
    old format, and causal_patching_analysis.py's bootstrap-over-templates
    logic (grouping by stigma1/stigma2 and sampling whatever rows differ
    within a pair) works unchanged whether what varies row-to-row is just
    pattern_id or (pattern_id, wording_id) -- more rows per pair just makes
    that bootstrap more robust."""
    ind1_parts, ind2_parts, combo12_parts, combo21_parts, base_parts, scenario_parts = [], [], [], [], [], []

    for pid in patterns:
        for w in wordings:
            rel = f"activations/model={model}/layer={layer:02d}/p{pid:02d}_w{w}.npz"
            local_path = _download(bucket, prefix, rel, cache_dir)
            with np.load(local_path, allow_pickle=False) as d:
                singles_vec, singles_stigma = d["singles_vec"], d["singles_stigma"]
                singles_idx = {s: i for i, s in enumerate(singles_stigma)}
                base_vec = d["base_vec"][0]
                combo_vec = d["combo_vec"]
                s1_arr, s2_arr = d["combo_stigma1"], d["combo_stigma2"]
                combo_idx = {(s1_arr[i], s2_arr[i]): i for i in range(len(s1_arr))}

                seen = set()
                for i in range(len(s1_arr)):
                    pair_key = tuple(sorted((s1_arr[i], s2_arr[i])))
                    if pair_key in seen:
                        continue
                    seen.add(pair_key)
                    a, b = pair_key
                    # the 68 deliberately-excluded near-synonym ordered pairs can leave
                    # just ONE direction of an unordered pair missing -- both (a,b) and
                    # (b,a) must exist, checked before indexing either, or this pair's
                    # combo12/combo21 split would silently KeyError or (worse, if only
                    # checking one direction) read a stale index into the wrong row.
                    if a not in singles_idx or b not in singles_idx or (a, b) not in combo_idx or (b, a) not in combo_idx:
                        continue
                    ind1_parts.append(singles_vec[singles_idx[a]])
                    ind2_parts.append(singles_vec[singles_idx[b]])
                    combo12_parts.append(combo_vec[combo_idx[(a, b)]])
                    combo21_parts.append(combo_vec[combo_idx[(b, a)]])
                    base_parts.append(base_vec)
                    scenario_parts.append((a, b, pid, w))

    if not scenario_parts:
        raise FileNotFoundError(f"No usable rows for '{model}' layer {layer}, "
                                 f"patterns={patterns}, wordings={wordings}.")
    return {
        "ind1": np.stack(ind1_parts).astype(np.float32),
        "ind2": np.stack(ind2_parts).astype(np.float32),
        "combo12": np.stack(combo12_parts).astype(np.float32),
        "combo21": np.stack(combo21_parts).astype(np.float32),
        "base": np.stack(base_parts).astype(np.float32),
        "scenario_ids": np.array(scenario_parts, dtype=object),
    }


def load_readout(model: str, patterns: list[int], wordings: list[int],
                  cache_dir: Path = DEFAULT_CACHE_DIR,
                  bucket: str = DEFAULT_BUCKET, prefix: str = DEFAULT_PREFIX) -> pd.DataFrame:
    """Real logit(yes)-logit(no) for base/singles/combos, read straight from
    the extraction run's own forward pass -- no model, no projection, exact.
    One row per (pattern_id, wording_id, prompt); 'kind' is 'base', 'single',
    or 'combo'."""
    rows = []
    for pid in patterns:
        for w in wordings:
            rel = f"readout/model={model}/p{pid:02d}_w{w}.npz"
            local_path = _download(bucket, prefix, rel, cache_dir)
            with np.load(local_path, allow_pickle=False) as d:
                n = len(d["kind"])
                logit_diff = np.log(d["p_yes"]) - np.log(d["p_no"])
                rows.append(pd.DataFrame({
                    "pattern_id": np.full(n, int(d["pattern_id"])),
                    "wording_id": np.full(n, int(d["wording_id"])),
                    "kind": d["kind"],
                    "stigma1": d["stigma1"],
                    "stigma2": d["stigma2"],
                    "p_yes": d["p_yes"],
                    "p_no": d["p_no"],
                    "logit_diff": logit_diff,
                }))
    return pd.concat(rows, ignore_index=True)
