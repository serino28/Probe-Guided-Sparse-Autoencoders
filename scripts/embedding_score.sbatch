#!/bin/bash
#SBATCH --job-name=embed_score
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --partition=boost_usr_prod      # adjust to your cluster partition
#SBATCH --array=0-9
#SBATCH --output=embed_%A_%a.out
#SBATCH --error=embed_%A_%a.err

module purge
module load gcc/12.2.0
module load cuda/12.2

cd $WORK/probesae
source .venv/bin/activate

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=$WORK/cache/huggingface

# ---------------------------------------------------------------------------
# Map SLURM array task ID → (family, domain, condition)
# 10 tasks covering all family × domain × condition combinations
# ---------------------------------------------------------------------------
FAMILIES=(  gemma    llama    llama    llama    gemma    gemma    gemma    llama    llama    llama  )
DOMAINS=(   toxicity toxicity toxicity toxicity sentiment sentiment sentiment sentiment sentiment sentiment )
CONDITIONS=(b0       base     b0       ft       base     b0       ft       base     b0       ft     )

FAM=${FAMILIES[$SLURM_ARRAY_TASK_ID]}
DOM=${DOMAINS[$SLURM_ARRAY_TASK_ID]}
COND=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}

if   [ "$FAM" = "gemma" ] && [ "$DOM" = "toxicity"  ]; then LAYERS="13 16 24 25"
elif [ "$FAM" = "gemma" ] && [ "$DOM" = "sentiment" ]; then LAYERS="22 23 24 25"
else                                                         LAYERS="16 17 18 19"
fi

echo "Task $SLURM_ARRAY_TASK_ID: $FAM $DOM [$COND] layers $LAYERS"

python -m autointerp.run_autointerp \
    --family   "$FAM"   \
    --domain   "$DOM"   \
    --condition "$COND" \
    --layers   $LAYERS  \
    --top_k    50       \
    --steps    embedding
