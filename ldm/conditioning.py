"""Phase 3: the conditioning encoder tau_theta turning a class label into a token sequence."""

import torch
import torch.nn as nn

from .config import CondConfig, NULL_CLASS


class ConditionEncoder(nn.Module):
    """tau_theta: label -> (B, L, d_tau) tokens, so a scalar class behaves like a text sequence."""

    def __init__(self, cfg: CondConfig = None):
        super().__init__()
        self.cfg = cfg or CondConfig()
        # 11 identifiers: digits 0-9 plus the null token used by classifier-free guidance.
        self.embedding = nn.Embedding(self.cfg.num_embeddings, self.cfg.embed_dim)
        self.proj = nn.Linear(self.cfg.embed_dim, self.cfg.num_tokens * self.cfg.token_dim)
        # Keeps token magnitudes stable so the attention logits do not blow up early on.
        self.norm = nn.LayerNorm(self.cfg.token_dim)

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        tokens = self.proj(self.embedding(labels))
        tokens = tokens.view(labels.size(0), self.cfg.num_tokens, self.cfg.token_dim)
        return self.norm(tokens)


def drop_to_null(labels: torch.Tensor, p_drop: float, generator: torch.Generator = None) -> torch.Tensor:
    """Randomly replace labels with the null identifier, giving CFG its unconditional branch."""
    if p_drop <= 0:
        return labels
    mask = torch.rand(labels.shape, device=labels.device, generator=generator) < p_drop
    return torch.where(mask, torch.full_like(labels, NULL_CLASS), labels)


def null_labels(batch_size: int, device) -> torch.Tensor:
    """A full batch of null identifiers for the unconditional pass at inference."""
    return torch.full((batch_size,), NULL_CLASS, dtype=torch.long, device=device)
