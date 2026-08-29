import torch
import torch.nn as nn
from types import SimpleNamespace


class TopKSAE(nn.Module):
    """
    Sparse Autoencoder with TopK activation — the architecture used by LlamaScope.

    Encoding:
        x' = x - b_dec                     (pre-conditioning)
        pre = x' @ W_enc + b_enc           (linear projection)
        z   = topk(relu(pre), k=k)         (TopK sparsification)

    Decoding:
        x_hat = z @ W_dec + b_dec

    Original LlamaScope checkpoint keys:
        encoder.weight  [d_sae, d_in]
        encoder.bias    [d_sae]
        decoder.weight  [d_in,  d_sae]
        decoder.bias    [d_in]
    """

    def __init__(self, d_in: int, d_sae: int, k: int):
        super().__init__()
        self.k = k
        self.d_sae = d_sae
        self.W_enc = nn.Parameter(torch.zeros(d_in, d_sae))   # [d_in, d_sae]
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.zeros(d_sae, d_in))   # [d_sae, d_in]
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # LlamaScope does NOT subtract b_dec before encoding (section 3.3.4 technical report).
        # b_dec is used only in the decoder: x_hat = z @ W_dec + b_dec
        pre_acts = x @ self.W_enc + self.b_enc
        pre_relu = pre_acts.relu()

        # TopK: keep top-k activations per sample, zero the rest
        topk_vals, topk_idx = torch.topk(pre_relu, k=self.k, dim=-1)
        acts = torch.zeros_like(pre_relu)
        acts.scatter_(-1, topk_idx, topk_vals)
        return acts

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor):
        z     = self.encode(x)
        x_hat = self.decode(z)
        return SimpleNamespace(feature_acts=z, sae_out=x_hat)
