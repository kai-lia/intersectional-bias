#!/bin/bash
#SBATCH --job-name=bias_causal_patching
#SBATCH --account=fc_scando
#SBATCH --partition=savio3_gpu
#SBATCH --qos=gtx2080_gpu3_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/global/home/users/martinsonkaiona/bias_causal_patching_%j.out
#SBATCH --error=/global/home/users/martinsonkaiona/bias_causal_patching_%j.err
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=martinsonkaiona@gmail.com

set -e

export PATH="/global/home/users/martinsonkaiona/.conda/envs/anlpenv/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$HOME/bias-intersectional"

# Same conda env as AI_Narratives (anlpenv) -- shares torch/transformers/
# accelerate pins already. Still needs this project's additions:
#   python -m pip install nnsight scipy matplotlib bitsandbytes google-cloud-storage
# (one-time, not every run)

# GCS auth: causal_patching.py downloads activation/readout shards itself
# via the google-cloud-storage client (not the gsutil/gcloud CLI -- Savio
# compute nodes don't have the Cloud SDK, and installing it for one job is
# more than this needs). That client wants Application Default Credentials,
# which a headless cluster node can't get via the interactive
# `gcloud auth application-default login` browser flow. Use a service
# account key instead:
#   1. Locally:  gcloud iam service-accounts create causal-patching-reader \
#                    --project=intersectionality-510622
#                gcloud projects add-iam-policy-binding intersectionality-510622 \
#                    --member="serviceAccount:causal-patching-reader@intersectionality-510622.iam.gserviceaccount.com" \
#                    --role="roles/storage.objectViewer"
#                gcloud iam service-accounts keys create gcs-key.json \
#                    --iam-account=causal-patching-reader@intersectionality-510622.iam.gserviceaccount.com
#   2. rsync gcs-key.json to Savio:
#                rsync -av gcs-key.json martinsonkaiona@dtn.brc.berkeley.edu:~/bias-intersectional/
#   3. Uncomment the line below once the key is in place.
export GOOGLE_APPLICATION_CREDENTIALS="$HOME/bias-intersectional/gcs-key.json"

# Defaults reproduce granite's real run at layer 34 (see git history/PR
# description for how that layer was picked -- the two layer-sweep probes,
# 4/14/24/34/38 then 18/20/22/26/28/30, showed sign-match/recovery climbing
# monotonically toward the output: chance through layer 14, ~60% oracle
# recovery at layer 20, ~90% at layer 38; 34 was chosen as strong (95%
# oracle sign-match, 0.83 median oracle recovery) without sitting at the
# model's last couple of layers). For a different model (llama/mistral,
# 32 layers vs. granite's 40 -- the "late enough" layer is NOT the same
# absolute number), override via env vars, e.g. for that model's own cheap
# diagnostic sweep before picking its real-run layer:
#   MODEL=llama LAYERS="4 11 19 27 30" PAIRS_SAMPLE=15 N_PATTERNS=10 \
#       TAG=_savio_layersweep sbatch jobs/causal_patching_job.sh
MODEL=${MODEL:-granite}
LAYERS=${LAYERS:-"34"}
PAIRS_SAMPLE=${PAIRS_SAMPLE:-150}
N_PATTERNS=${N_PATTERNS:-}
TAG=${TAG:-"_savio_real_layer34"}

ARGS=(--model "$MODEL" --layers $LAYERS --wordings 0 --quantize 8bit \
      --pairs-sample "$PAIRS_SAMPLE" --max-forward-passes 50000 --tag "$TAG")
if [ -n "$N_PATTERNS" ]; then
    ARGS+=(--n-patterns "$N_PATTERNS")
fi

python pt2_test/causal_patching.py "${ARGS[@]}"
