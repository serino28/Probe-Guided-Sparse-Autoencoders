"""
Grid search configuration for LLaMA-3.1-8B toxicity SAE fine-tuning.
Architecture: LlamaScope TopK (k=50, d_sae=32768, d_in=4096).
"""

GRID_PARAMS = {
    "layers": [16, 17, 18, 19],
    "beta_class": [1.0, 5.0, 10.0, 15.0, 20.0, 50.0],
    "train_samples": [40000, 60000, 80000, 100000],
    "epochs": [3, 5],
}

# beta_distill is hardcoded to 0.0 in all training scripts — not a grid parameter.

MODEL_FAMILY = "llama"
SAE_ARCHITECTURE = "topk"
BATCH_SIZE = 16
LEARNING_RATE = 5e-5

DATA_DIR = "./data_raw/llama"
SAE_DIR = "./sae_checkpoints"
