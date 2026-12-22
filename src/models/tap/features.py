"""Residue features for the fitted TAP predictor."""
import torch

from src.models.encoders.iplm_interface import tokenize_peptides


def _window(length: int, mode: str) -> list[int]:
    """Select three N-terminal and six C-terminal positions."""
    if mode == "first9":
        return list(range(9))
    first = [min(i, length - 1) for i in range(3)]
    last = list(range(max(0, length - 6), length))
    return first + [last[0]] * (6 - len(last)) + last


@torch.no_grad()
def emb_residues(enc, peptides, window="n3c6", batch_size=64):
    """Return features with shape (peptides, 9, width)."""
    device = enc.embedding.weight.device
    out = []
    for i in range(0, len(peptides), batch_size):
        batch = peptides[i:i + batch_size]
        ids, _ = tokenize_peptides(batch)
        h = enc.norm_in(enc.drop(enc.pos_enc(enc.embedding(ids.to(device)))))
        positions = [_window(len(p), window) for p in batch]
        indices = torch.tensor(positions, device=device) + 1  # Skip CLS.
        selected = torch.gather(h, 1, indices.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        out.append(selected.float().cpu())
    return torch.cat(out).numpy()
