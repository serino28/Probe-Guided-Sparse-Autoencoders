"""
Shared evaluation utilities: L0, R², MSE, AUROC, probe training.
Works with TopKSAE (probesae) and sae_lens JumpReLU SAEs.
"""
import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, r2_score


def get_z_sparse(sae, X: torch.Tensor, device: str = "cuda", batch_size: int = 64) -> torch.Tensor:
    """Extract sparse feature activations for all samples in X."""
    out = []
    sae.eval()
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = X[i : i + batch_size].to(device, dtype=torch.float32)
            if hasattr(sae, "encode"):
                z = sae.encode(batch)
            else:
                z = sae(batch).feature_acts
            if z.dim() == 3 and z.size(1) == 1:
                z = z.squeeze(1)
            out.append(z.cpu())
    return torch.cat(out, dim=0)


def get_reconstructions(sae, X: torch.Tensor, device: str = "cuda", batch_size: int = 64) -> torch.Tensor:
    """Get SAE reconstructions for all samples in X."""
    out = []
    sae.eval()
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = X[i : i + batch_size].to(device, dtype=torch.float32)
            result = sae(batch)
            if hasattr(result, "sae_out"):
                recon = result.sae_out
            elif hasattr(result, "reconstruction"):
                recon = result.reconstruction
            elif isinstance(result, torch.Tensor):
                recon = result
            else:
                raise ValueError(f"Unexpected SAE output type: {type(result)}")
            if recon.dim() == 3 and recon.size(1) == 1:
                recon = recon.squeeze(1)
            out.append(recon.cpu())
    return torch.cat(out, dim=0)


def compute_l0(z: torch.Tensor) -> float:
    return float((z > 0).float().sum(dim=1).mean())


def compute_r2(x_orig: torch.Tensor, x_recon: torch.Tensor) -> float:
    return float(r2_score(
        x_orig.cpu().float().numpy().flatten(),
        x_recon.cpu().float().numpy().flatten(),
    ))


def compute_mse(x_orig: torch.Tensor, x_recon: torch.Tensor) -> float:
    return float(((x_orig.cpu().float() - x_recon.cpu().float()) ** 2).mean())


def train_probe(X_train: torch.Tensor, y_train: torch.Tensor) -> LogisticRegression:
    clf = LogisticRegression(solver="liblinear", max_iter=200, random_state=42)
    clf.fit(X_train.cpu().float().numpy(), y_train.cpu().numpy())
    return clf


def eval_probe_auroc(
    X_train: torch.Tensor, y_train: torch.Tensor,
    X_test: torch.Tensor,  y_test: torch.Tensor,
) -> float:
    clf = train_probe(X_train, y_train)
    probs = clf.predict_proba(X_test.cpu().float().numpy())[:, 1]
    return float(roc_auc_score(y_test.cpu().numpy(), probs))
