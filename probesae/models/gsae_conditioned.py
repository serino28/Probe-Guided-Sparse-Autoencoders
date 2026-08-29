import torch
import torch.nn as nn
import torch.nn.functional as F


class GSAEConditionedSAE(nn.Module):
    """
    G-SAE-style conditioned fine-tuning wrapper (Härle et al. 2025,
    "Measuring and Guiding Monosemanticity").

    Reproduces the conditioning loss from the official repo
    (`ml-research/measuring-and-guiding-monosemanticity`,
    `train/determined_trails.py::cond_loss_fn`):

        cond_loss = BCE(sigmoid(latents_pre_act[:, :L]), y)
        total     = MSE(x_hat, x) + cond_weight · cond_loss

    Key points faithfully matched:
      * Conditioning is applied to the **pre-activation** of the reserved latent
        block (the first `L` indices), with G-SAE's own sigmoid — so it is
        independent of the SAE's main activation (JumpReLU or TopK).
      * For a single binary concept L = 1: index 0 is the reserved concept dim,
        driven toward 1 when the concept is present and 0 otherwise.
      * Conditioning weight defaults to 1.0 (their `cond_loss_scaling = 1`).

    This is the methodological counterpart to TaskGuidedSAE (ProbeSAE): instead
    of a *learned* linear head over the full post-activation code, G-SAE forces a
    *fixed reserved* pre-activation latent to encode the concept.
    """

    def __init__(self, sae, cond_weight: float = 1.0, n_reserved: int = 1,
                 reserved_start: int = 0):
        super().__init__()
        self.sae = sae
        self.cond_weight = cond_weight
        self.n_reserved = n_reserved
        self.reserved_start = reserved_start

    def _pre_activation(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encoder pre-activation for the reserved latent block:
            pre[:, j] = x · W_enc[:, j] + b_enc[j]
        Both base architectures store W_enc [d_in, d_sae], b_enc [d_sae] and do
        not subtract b_dec from the input (GemmaScope apply_b_dec_to_input=False;
        LlamaScope TopK does not subtract b_dec), so this matches their encoders.
        """
        s, e = self.reserved_start, self.reserved_start + self.n_reserved
        W = self.sae.W_enc[:, s:e]          # [d_in, L]
        b = self.sae.b_enc[s:e]             # [L]
        return x @ W + b                    # [batch, L]

    def forward(self, x, label, teacher_logits=None):
        # --- reconstruction (same path as TaskGuidedSAE) ---
        sae_out = self.sae(x)
        if isinstance(sae_out, torch.Tensor):
            x_reconstructed = sae_out
        elif hasattr(sae_out, "feature_acts"):
            x_reconstructed = (sae_out.sae_out if hasattr(sae_out, "sae_out")
                               else self.sae.decode(sae_out.feature_acts))
        elif isinstance(sae_out, tuple):
            x_reconstructed = sae_out[0]
        else:
            x_reconstructed = sae_out

        loss_recon = F.mse_loss(x_reconstructed, x)

        # --- G-SAE conditioning on the reserved pre-activation latent(s) ---
        pre = self._pre_activation(x)               # [batch, L]
        y = label.float()
        if y.dim() == 1:
            y = y.unsqueeze(-1)                      # [batch, 1] for L = 1
        cond_loss = F.binary_cross_entropy(torch.sigmoid(pre), y)

        total_loss = loss_recon + self.cond_weight * cond_loss

        return {
            "loss_internal": total_loss,
            "loss_recon": loss_recon.item(),
            "loss_cond": cond_loss.item(),
            "cond_logit": pre.detach(),
        }
