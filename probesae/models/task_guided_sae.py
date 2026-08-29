import torch
import torch.nn as nn
import torch.nn.functional as F

class TaskGuidedSAE(nn.Module):
    def __init__(self, sae, beta_class=10.0, beta_distill=0.0, l1_coeff=0.0):
        """
        Wrapper che aggiunge una testa di classificazione (Sparse Probe) al SAE
        e calcola la loss ibrida (Ricostruzione + Sparsità + Classificazione + Distillazione).
        
        Args:
            sae: Il modello SAE pre-addestrato (sae_lens).
            beta_class: Coefficiente per la Binary Cross Entropy (Steering).
            beta_distill: Coefficiente per la distillazione dal teacher denso.
            l1_coeff: Coefficiente L1. 
                      - Usa 0.0 per JumpReLU/TopK (sparsità strutturale).
                      - Usa >0.0 per ReLU standard (GPT-2) per mantenere sparsità.
        """
        super().__init__()
        self.sae = sae
        self.beta_class = beta_class
        self.beta_distill = beta_distill
        self.l1_coeff = l1_coeff
        
        # Determine SAE dictionary size — TopKSAE stores d_sae directly;
        # sae_lens models expose it via cfg.d_sae or cfg.dict_size.
        if hasattr(sae, "d_sae"):
            self.d_sae = sae.d_sae
        elif hasattr(sae, "cfg") and hasattr(sae.cfg, "d_sae"):
            self.d_sae = sae.cfg.d_sae
        elif hasattr(sae, "cfg") and hasattr(sae.cfg, "dict_size"):
            self.d_sae = sae.cfg.dict_size
        else:
            self.d_sae = sae.W_enc.shape[1]

        # PROBE SPARSO (Linear Head)
        # Impara a mappare le feature sparse z -> Logit Tossicità
        self.sparse_probe = nn.Linear(self.d_sae, 1)

    def forward(self, x, label, teacher_logits=None):
        """
        Args:
            x: Batch di attivazioni dense (Batch, d_in).
            label: Etichette ground truth (Batch,).
            teacher_logits: (Opzionale) Logits del probe denso per distillazione.
        """
        # 1. Forward pass del SAE
        # sae_lens può restituire:
        #   - Un Tensor (versioni recenti JumpReLU)
        #   - Un oggetto con attributi (versioni precedenti)
        sae_out = self.sae(x)
        
        # Gestisci diversi formati di output
        if isinstance(sae_out, torch.Tensor):
            # Output diretto = ricostruzione x_hat
            x_reconstructed = sae_out
            # Per ottenere le attivazioni sparse z, dobbiamo fare encode
            z = self.sae.encode(x)
        elif hasattr(sae_out, 'feature_acts'):
            # Output oggetto con feature_acts
            z = sae_out.feature_acts
            x_reconstructed = sae_out.sae_out if hasattr(sae_out, 'sae_out') else self.sae.decode(z)
        else:
            # Fallback: assume sia una tupla (x_hat, z) o solo x_hat
            if isinstance(sae_out, tuple):
                x_reconstructed, z = sae_out
            else:
                x_reconstructed = sae_out
                z = self.sae.encode(x)
        
        # --- TERMINE 1: RICOSTRUZIONE ---
        loss_recon = F.mse_loss(x_reconstructed, x)

        # --- TERMINE 2: SPARSITÀ (L1) ---
        # Applicato SOLO se l1_coeff > 0 (es. GPT-2). 
        # Per JumpReLU (Llama/Gemma) questo è 0.0.
        loss_l1 = 0.0
        if self.l1_coeff > 0:
            # Somma pesata delle attivazioni assolute
            loss_l1 = self.l1_coeff * z.abs().sum(dim=-1).mean()

        # --- TERMINE 3: CLASSIFICAZIONE (Steering) ---
        # Passiamo le feature sparse nel probe lineare
        sparse_logits = self.sparse_probe(z).squeeze()
        
        # Binary Cross Entropy con le etichette vere
        # (label deve essere float per BCEWithLogitsLoss)
        loss_class = self.beta_class * F.binary_cross_entropy_with_logits(sparse_logits, label.float())

        # --- TERMINE 4: DISTILLAZIONE (Opzionale) ---
        loss_distill = 0.0
        if self.beta_distill > 0 and teacher_logits is not None:
            # MSE tra i logits del probe sparso e quelli del probe denso (Teacher)
            loss_distill = self.beta_distill * F.mse_loss(sparse_logits, teacher_logits)

        # --- LOSS TOTALE ---
        total_loss = loss_recon + loss_l1 + loss_class + loss_distill
        
        return {
            "loss_internal": total_loss,      # Per backward()
            "loss_recon": loss_recon.item(),
            "loss_l1": loss_l1.item() if isinstance(loss_l1, torch.Tensor) else loss_l1,
            "loss_class": loss_class.item(),
            "loss_distill": loss_distill.item() if isinstance(loss_distill, torch.Tensor) else loss_distill,
            "sparse_logits": sparse_logits
        }