#!/usr/bin/env python3
"""Triangular relational inference on a trained iPepFoundIMM head.

    python scripts/tri.py --peptide KLVVVGADGV --allele HLA-A*02:01 --out triads.csv
    python scripts/tri.py --peptide KLVVVGADGV --reference KLVVVGAGGV \
        --allele HLA-A*02:01 --out triads.csv

Use `--reference` to compare two peptides. Each output row gives the contribution
of one residue triad (i, j | k) to the model update or the difference between
updates. Rows are ranked by absolute relevance. These scores do not establish
physical three-body interactions.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.imm.inference import ImmEnsembleDeployed          # noqa: E402
from src.interpretation import (                                 # noqa: E402
    TriangleCapture,
    contrast_triangular_relations,
    extract_triangular_core,
    infer_triangular_relations,
)
from src.models.pair.pair_repr import N_MHC, N_PEP               # noqa: E402
from src.utils.mhc_sequences import get_mhc_db                   # noqa: E402


def token_labels(peptide: str, allele: str) -> tuple[list[str], list[str]]:
    """Per-token label and type for the 14 peptide and 34 groove positions."""
    groove = get_mhc_db().get_sequence(allele)
    if groove is None:
        raise SystemExit(f"allele {allele!r} is not in the pseudo-sequence table")
    pep = [f"P{i + 1}{peptide[i]}" if i < len(peptide) else f"P{i + 1}-" for i in range(N_PEP)]
    mhc = [f"M{i + 1:02d}{groove[i]}" for i in range(N_MHC)]
    return pep + mhc, ["peptide"] * N_PEP + ["mhc"] * N_MHC


def capture_factors(ens: ImmEnsembleDeployed, peptide: str, allele: str, member: int, block: int):
    """Factors of one triangle block for one peptide-allele pair."""
    models = ens.load()._models
    if not 0 <= member < len(models):
        raise SystemExit(f"--member must be between 0 and {len(models) - 1}")
    model = models[member]
    with TriangleCapture(model) as cap:
        ens.member_scores([peptide], [allele])
        if not cap.factors:
            raise SystemExit("no triangle block ran; the head has no pair trunk")
        if not -len(cap.factors) <= block < len(cap.factors):
            raise SystemExit(f"Invalid --block for {len(cap.factors)} triangle blocks")
        return cap.factors[block]


def main() -> None:
    ap = argparse.ArgumentParser(description="Triangular relational inference on iPepFoundIMM.")
    ap.add_argument("--peptide", required=True)
    ap.add_argument("--allele", required=True)
    ap.add_argument("--reference", help="second peptide; switches to contrastive TRI")
    ap.add_argument("--out", help="CSV to write; prints to stdout when omitted")
    ap.add_argument("--member", type=int, default=0, help="ensemble head index")
    ap.add_argument("--block", type=int, default=-1, help="triangle block, in forward order")
    ap.add_argument("--coverage", type=float, default=0.80)
    ap.add_argument("--max-triads", type=int, default=50)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    if not 0 < a.coverage <= 1 or a.max_triads < 1:
        ap.error("Use 0 < --coverage <= 1 and --max-triads >= 1")
    ens = ImmEnsembleDeployed(device=a.device)
    case = capture_factors(ens, a.peptide, a.allele, a.member, a.block)
    labels, types = token_labels(a.peptide, a.allele)
    node_mask = case.node_mask().cpu().numpy()

    if a.reference:
        if len(a.reference) != len(a.peptide):
            raise SystemExit("case and reference peptides must be the same length")
        ref = capture_factors(ens, a.reference, a.allele, a.member, a.block)
        result = contrast_triangular_relations(
            case.a[0].cpu().numpy(), case.b[0].cpu().numpy(),
            ref.a[0].cpu().numpy(), ref.b[0].cpu().numpy(),
            output_case=case.output[0].cpu().numpy(),
            output_reference=ref.output[0].cpu().numpy(),
            node_mask=node_mask)
    else:
        result = infer_triangular_relations(
            case.a[0].cpu().numpy(), case.b[0].cpu().numpy(),
            output=case.output[0].cpu().numpy(), node_mask=node_mask)

    core = extract_triangular_core(result, coverage=a.coverage, max_triads=a.max_triads,
                                   node_labels=labels, node_types=types)
    worst = float(np.abs(result.edge_conservation_error()).max())
    print(f"mode={result.mode} triads={len(core)} "
          f"coverage={core.attrs['achieved_coverage']:.3f} "
          f"max|conservation error|={worst:.2e}")
    if a.out:
        core.to_csv(a.out, index=False)
        print(f"wrote {a.out}")
    else:
        print(core.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
