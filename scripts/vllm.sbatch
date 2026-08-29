#!/bin/bash
#SBATCH --job-name=vllm-server
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --partition=boost_usr_prod      # adjust to your cluster partition
#SBATCH --output=vllm_%j.out
#SBATCH --error=vllm_%j.err

module purge
module load gcc/12.2.0
module load cuda/12.2

cd $SLURM_SUBMIT_DIR

# ---------------------------------------------------------------------------
# InfiniBand settings (required on clusters with IB interconnect, e.g. Leonardo)
# Comment out if your cluster uses a different network fabric.
# ---------------------------------------------------------------------------
export NCCL_NET=IB
export NCCL_IB_ENABLE=1
export NCCL_P2P_LEVEL=NVL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Save head node IP so autointerp.sbatch can connect to this server
export HEAD_NODE=$(scontrol show hostnames $SLURM_NODELIST | head -n1)
export HEAD_NODE_IP=$(getent hosts $HEAD_NODE | awk '{print $1}')
echo "$HEAD_NODE_IP" > "$SLURM_SUBMIT_DIR/head_node_ip.txt"

echo "Job ID:    $SLURM_JOB_ID"
echo "Head node: $HEAD_NODE ($HEAD_NODE_IP)"

# ---------------------------------------------------------------------------
# Launch vLLM server
# Adjust --model to the LLM you want to use for explanation generation.
# The autointerp pipeline connects to http://{HEAD_NODE_IP}:8000/v1
# ---------------------------------------------------------------------------
python -m vllm.entrypoints.openai.api_server \
    --model /path/to/your/llm \
    --tensor-parallel-size 4 \
    --port 8000 \
    --host 0.0.0.0
