#!/bin/bash
#SBATCH --job-name=autointerp_gsae
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --partition=boost_usr_prod      # adjust to your cluster partition
#SBATCH --output=autointerp_gsae_%j.out
#SBATCH --error=autointerp_gsae_%j.err

# ---------------------------------------------------------------------------
# Auto-interpretability for the G-SAE condition (all 16 cells:
# 2 families x 2 domains x 4 layers). Full 5-step pipeline:
#   extract -> explain (LLM) -> merge -> recall (LLM) -> embedding
#
# PREREQUISITES on Leonardo (see scripts/AUTOINTERP_GSAE_LEONARDO.md):
#   1. The 16 G-SAE checkpoints under  models/{domain}/{family}/{family}_L{layer}_GSAE.pt
#   2. The cached activations under data_raw/ (already present from prior runs)
#   3. The updated autointerp code (gsae branches) pulled/synced
#   4. An LLM backend: vLLM server (scripts/vllm.sbatch) or Azure creds in .env
#
# Output (will NOT overwrite base/b0/ft — filenames carry the 'gsae' tag):
#   results/{domain}/{family}_autointerp/{family}_L{layer}_gsae_*.json
# ---------------------------------------------------------------------------

module purge
module load gcc/12.2.0
module load cuda/12.2

cd $WORK/probesae
source .venv/bin/activate

# ---- LLM backend: vLLM (self-hosted) or Azure OpenAI ----
VLLM_IP_FILE="$WORK/probesae/scripts/head_node_ip.txt"
if [ -f "$VLLM_IP_FILE" ]; then
    HEAD_NODE_IP=$(cat "$VLLM_IP_FILE")
    export VLLM_API_URL="http://${HEAD_NODE_IP}:8000/v1"
    export VLLM_MODEL="your-model-name"
    echo "Using vLLM at $VLLM_API_URL"
    if ! curl -sf "$VLLM_API_URL/models" > /dev/null; then
        echo "WARNING: vLLM not responding — falling back to Azure."
        unset VLLM_API_URL
    fi
else
    echo "head_node_ip.txt not found — using Azure credentials from .env"
fi

echo "Job ID: $SLURM_JOB_ID  |  Node: $(hostname)"

# ---- Run the full pipeline for the gsae condition across all 16 cells ----
# (--condition gsae overrides the condition for every default family/domain/layer)
python -m autointerp.run_autointerp \
    --condition gsae \
    --top_k 50 \
    --workers 10
