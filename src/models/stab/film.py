"""Assay- and temperature-conditioned stability head."""
import torch
from torch import nn


class Stage3FiLM(nn.Module):
    """Condition STAB S1 features on assay and temperature to predict log1p(hours) for S2."""
    def __init__(self, base, n_assays=4, assay_emb=32, temp_dim=16, film_hidden=128, hidden=256, dropout=0.3):
        super().__init__()
        self.base = base
        assert getattr(base, "use_anchor", False), "expects the STAB anchor-on AttentionPoolModel"
        with torch.no_grad():
            f = self._features(["AAAAAAAAA"], ["HLA-A*02:01"])
        feat_dim = f.shape[1]
        self.feat_dim = feat_dim
        self.assay_emb = nn.Embedding(n_assays, assay_emb)
        self.temp_enc = nn.Sequential(nn.Linear(1, temp_dim), nn.GELU(), nn.Linear(temp_dim, temp_dim))
        cond_dim = assay_emb + temp_dim
        self.film_l1 = nn.Linear(cond_dim, film_hidden)
        self.film_l2 = nn.Linear(film_hidden, 2 * feat_dim)
        nn.init.zeros_(self.film_l2.weight); nn.init.zeros_(self.film_l2.bias)  # identity FiLM at init
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Linear(feat_dim, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))

    def _features(self, peptides, alleles):
        b = self.base
        H, M = b.peptide_encoder(peptides)
        dev = next(b.head.parameters()).device
        H = H.to(dev); M = M.to(dev)
        m = b._encode_mhc(alleles).to(dev)
        emb = b.peptide_embedder
        parts = [emb.main_pool(m, H, M), emb.anchor_pool(m, H, b._anchor_mask(M)), m]
        feat = torch.cat(parts, dim=-1)
        if b.feature_norm is not None:
            feat = b.feature_norm(feat)
        return feat

    def forward(self, peptides, alleles, assay_idx, temp):
        feat = self._features(peptides, alleles)
        cond = torch.cat([self.assay_emb(assay_idx), self.temp_enc(temp.unsqueeze(-1))], dim=-1)
        gamma, beta = self.film_l2(torch.nn.functional.gelu(self.film_l1(cond))).chunk(2, dim=-1)
        feat = feat * (1.0 + gamma) + beta
        return self.head(feat).squeeze(-1)
