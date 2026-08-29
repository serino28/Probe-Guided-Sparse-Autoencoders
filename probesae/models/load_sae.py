import torch
from .topk_sae import TopKSAE


def _remap_llama_state_dict(raw: dict) -> dict:
    """
    LlamaScope checkpoint keys (encoder/decoder convention) → TopKSAE keys (W_enc/W_dec).

    Raw shapes:
        encoder.weight [d_sae, d_in]  → W_enc [d_in, d_sae]  (transpose)
        encoder.bias   [d_sae]        → b_enc [d_sae]
        decoder.weight [d_in,  d_sae] → W_dec [d_sae, d_in]  (transpose)
        decoder.bias   [d_in]         → b_dec [d_in]
    """
    return {
        "W_enc": raw["encoder.weight"].T.contiguous(),
        "b_enc": raw["encoder.bias"],
        "W_dec": raw["decoder.weight"].T.contiguous(),
        "b_dec": raw["decoder.bias"],
    }


def _load_topk_state_dict(ckpt: dict) -> dict:
    """
    Normalise any LLaMA TopK checkpoint into W_enc/b_enc/W_dec/b_dec.

    Handles three storage variants:
      1. Raw LlamaScope format  : encoder.weight / decoder.weight (need transpose)
      2. Direct fine-tuned format: W_enc / W_dec (already correct shape)
      3. TaskGuidedSAE wrapped  : sae.W_enc / sae.W_dec (strip prefix)
    """
    sd = ckpt.get("state_dict") or ckpt.get("model_state", {})

    # Variant 3: TaskGuidedSAE wrapper — strip "sae." prefix
    if any(k.startswith("sae.") for k in sd):
        sd = {k[len("sae."):]: v for k, v in sd.items() if k.startswith("sae.")}

    # Variant 1: raw LlamaScope encoder/decoder keys
    if "encoder.weight" in sd:
        return _remap_llama_state_dict(sd)

    # Variant 2: already in W_enc / W_dec form
    return {k: v for k, v in sd.items() if k in ("W_enc", "b_enc", "W_dec", "b_dec")}


def load_sae(model_family: str, layer: int, checkpoint_path: str):
    if model_family == "llama":
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg   = ckpt.get("cfg", {})
        d_in  = cfg.get("d_in",  4096)
        d_sae = cfg.get("d_sae", 32768)
        k     = cfg.get("k",     50)
        sae   = TopKSAE(d_in=d_in, d_sae=d_sae, k=k)
        sae.load_state_dict(_load_topk_state_dict(ckpt), strict=True)
        sae.to(dtype=torch.float32)
        sae.eval()
        return sae
    elif model_family == "gemma":
        from sae_lens.saes.jumprelu_sae import JumpReLUSAE, JumpReLUSAEConfig
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        if "cfg" in ckpt:
            # GemmaScope base format: {"cfg": JumpReLUSAEConfig, "state_dict": {...}}
            sae = JumpReLUSAE(ckpt["cfg"])
            sae.load_state_dict(ckpt["state_dict"])
        elif "sae_cfg" in ckpt:
            # ProbeSAE fine-tuned format: {"sae_cfg": dict, "model_state": {"sae.<key>": ...}}
            c = ckpt["sae_cfg"]
            cfg = JumpReLUSAEConfig(
                d_in=c["d_in"],
                d_sae=c["d_sae"],
                dtype=c.get("dtype", "float32"),
                device="cpu",
                apply_b_dec_to_input=c.get("apply_b_dec_to_input", False),
                normalize_activations=c.get("normalize_activations", "none"),
                reshape_activations=c.get("reshape_activations", "none"),
            )
            sae = JumpReLUSAE(cfg)
            sd = {k[4:]: v for k, v in ckpt["model_state"].items() if k.startswith("sae.")}
            sae.load_state_dict(sd)
        else:
            raise KeyError(f"Unrecognised gemma checkpoint format in {checkpoint_path!r}. "
                           f"Expected 'cfg' or 'sae_cfg' key.")

        sae.to(dtype=torch.float32)
        sae.eval()
        return sae
    else:
        raise ValueError(f"Unknown model_family: {model_family!r}. Expected 'llama' or 'gemma'.")
