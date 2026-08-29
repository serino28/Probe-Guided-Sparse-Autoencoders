#!/bin/bash
#SBATCH --job-name=autointerp
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --partition=boost_usr_prod      # adjust to your cluster partition
#SBATCH --output=autointerp_%j.out
#SBATCH --error=autointerp_%j.err

module purge
module load gcc/12.2.0
module load cuda/12.2

cd $WORK/probesae
source .venv/bin/activate

# ---------------------------------------------------------------------------
# LLM backend: vLLM (self-hosted) or Azure OpenAI
# ---------------------------------------------------------------------------
# If running a vLLM server on a separate node, save its IP to head_node_ip.txt
# via a companion job (see scripts/vllm.sbatch) and this script picks it up.
# If the file is absent, the pipeline falls back to Azure credentials in .env.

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

# ---------------------------------------------------------------------------
# Run autointerp pipeline (all families/domains, all 5 steps)
# Remove --test to run the full pipeline; add --family/--domain to subset.
# ---------------------------------------------------------------------------
python -m autointerp.run_autointerp \
    --top_k 50 \
    --workers 10
