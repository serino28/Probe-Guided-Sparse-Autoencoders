"""
Grid search configuration for Gemma-2B SAE fine-tuning.
"""

GRID_PARAMS = {
    'layers': [13, 16, 24, 25],
    'beta_class': [1.0, 5.0, 10.0, 15.0, 20.0, 50.0],  # ANCHOR (dominant)
    'beta_distill': [0.0, 0.1, 0.5, 1.0, 2.0],  # REFINEMENT (supportive, <= beta_class)
    'train_samples': [40000, 60000, 80000, 100000],
    'l1_forcing': [0.0],  # JumpReLU doesn't need L1 forcing
    'epochs': [3]
}

# Anchoring & Refinement Strategy:
# - beta_class (1.0-50.0): DOMINANT weight for classification
# - beta_distill (0.0-2.0): SUPPORTIVE weight for distillation from dense probe
# - Relationship: beta_distill should be << beta_class (refinement, not replacement)

# Model-specific settings
MODEL_FAMILY = "gemma"
SAE_ARCHITECTURE = "jumprelu"
BATCH_SIZE = 32
LEARNING_RATE = 5e-5

# Data paths template
DATA_DIR_TEMPLATE = "./data/gemma"
SAE_PATH_TEMPLATE = "./sae_checkpoints/gemma_2b_L{layer}/sae.pt"

# Additional notes
NOTES = """
Gemma uses JumpReLU SAE from GemmaScope.
- No L1 regularization needed (threshold-based sparsity)
- width_16k SAEs with average L0~82
- Layers selected based on linear separability analysis
"""
