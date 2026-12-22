"""Measure patient Success@20 on the two Gartner et al. MMP tables."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.predict import SPEC, _asset_issues, weights_dir
from scripts.prioritize_neoantigens import select


# Figshare v2 checksums.
FILES = {
    "MmpsTestingSet.txt": "002002d3ef164efb299c377317cc35d6",
    "MmpsTrainingSet.txt": "8566fd5bc704eadcc2cd2cbfeb5a0fb5",
}
COLUMNS = {"ID": "patient_id", "key": "mutation_id", "Peptide Mutant": "peptide",
           "HLA": "allele", "Screening Status": "status"}
EXPECTED = (3_857_069, 13_302, 186, 96)


def read_cohort(directory: Path) -> pd.DataFrame:
    """Read screened pairs in source order, excluding placeholder candidates."""
    paths = [directory / name for name in FILES]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Missing {path}. Download both Gartner MMP tables.")
    blocks = []
    for path in paths:
        print(f"Reading {path.name}", flush=True)
        digest = hashlib.md5(usedforsecurity=False)
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != FILES[path.name]:
            raise ValueError(f"{path.name} differs from Figshare v2. Use the unmodified file.")
        for chunk in pd.read_csv(path, sep="\t", usecols=list(COLUMNS), dtype=str,
                                 na_filter=False, chunksize=200_000):
            chunk = chunk.rename(columns=COLUMNS)
            chunk["status"] = chunk.status.str.strip()
            rows = chunk.loc[chunk.status.isin(["CD8", "-"])].copy()
            for col in ("patient_id", "mutation_id", "peptide", "allele"):
                rows[col] = rows[col].str.strip()
            valid = rows.allele.ne("-") & rows.peptide.str.len().ge(8)
            blocks.append(rows.loc[valid])
    return pd.concat(blocks, ignore_index=True)


def mutation_table(rows: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Index each patient's mutations in order of first appearance."""
    groups = rows.groupby(["patient_id", "mutation_id"], sort=False)
    table = groups.status.first().reset_index()
    if (groups.status.nunique() != 1).any():
        raise ValueError("Inconsistent screening labels for a mutation")
    table["recognized"] = table.pop("status").eq("CD8")
    return table, groups.ngroup().to_numpy()


def patient_results(table: pd.DataFrame) -> pd.DataFrame:
    """Record hits in source order without exporting patient IDs or sequences."""
    records = []
    for code, (_, group) in enumerate(table.groupby("patient_id", sort=False)):
        head, tail = select(group.s_ap.to_numpy(), group.s_imm.to_numpy())
        head_hit = bool(group.recognized.iloc[head].any())
        tail_hit = bool(group.recognized.iloc[tail].any())
        records.append((code, head_hit, tail_hit, head_hit or tail_hit))
    return pd.DataFrame(records, columns=["patient_index", "hit_first_19", "hit_slot_20", "hit"])


def success_at_20(table: pd.DataFrame) -> tuple[int, int]:
    """Count patients with a recognized mutation in their selected shortlist."""
    results = patient_results(table)
    return int(results.hit.sum()), len(results)


def check_allele_features(ensemble, alleles: list[str]) -> None:
    """Check the two HLA spellings against the deployed IMM encoder."""
    import torch

    canonical = [a if "*" in a else a[:5] + "*" + a[5:] for a in alleles]
    features = ensemble._alleles(alleles)
    if (not torch.equal(features, ensemble._alleles(canonical))
            or not features.flatten(1).any(dim=1).all()):
        raise ValueError("Missing or inconsistent HLA features for Gartner alleles")


def score(rows: pd.DataFrame, device: str) -> None:
    """Score the released models in bounded batches without using outcome labels."""
    from src.models.imm.inference import ImmEnsembleDeployed
    from src.models.inference import CheckpointPredictor

    spec = SPEC["ap"]
    ap = CheckpointPredictor(str(weights_dir() / spec["needs"][0]), device=device,
                             batch_size=1024, task=spec["task"])
    imm = ImmEnsembleDeployed(device=device).load()
    if len(imm) != 5:
        raise ValueError("The Gartner benchmark requires five IMM heads")
    alleles = sorted(rows.allele.unique())
    check_allele_features(imm, alleles)
    print(f"Loaded one AP model and five IMM heads (mean probability). "
          f"Verified {len(alleles)} HLA alleles.", flush=True)
    for name, predict in (("s_ap", ap.predict_batch), ("s_imm", imm.predict)):
        scores = np.empty(len(rows))
        for start in range(0, len(rows), 32768):
            batch = rows.iloc[start:start + 32768]
            end = start + len(batch)
            scores[start:end] = predict(batch.peptide.tolist(), batch.allele.tolist())
            print(f"{name}: {end:,}/{len(rows):,}", flush=True)
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite {name} values")
        rows[name] = scores


def main() -> None:
    """Evaluate the complete fixed cohort and print aggregate counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with both MMP files")
    parser.add_argument("--patient-results", type=Path,
                        help="Write a new CSV with patient indices and shortlist outcomes")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    try:
        if args.patient_results and args.patient_results.exists():
            parser.error(f"Output already exists: {args.patient_results}")
        issues = _asset_issues(weights_dir(), tasks=("ap", "imm"))
        if issues:
            parser.error(f"Check release assets {issues}. Run python scripts/download_weights.py "
                         "--task ap --task imm")
        rows = read_cohort(args.data)
        table, codes = mutation_table(rows)
        counts = len(rows), len(table), int(table.recognized.sum()), table.patient_id.nunique()
        print("Candidate pairs, mutations, recognized, patients:", counts, flush=True)
        if counts != EXPECTED:
            raise ValueError(f"Expected {EXPECTED}. Check the Figshare file versions.")
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Released AP and IMM models on {device}", flush=True)
        score(rows, device)
        for col in ("s_ap", "s_imm"):
            table[col] = rows.groupby(codes)[col].max().to_numpy()
        results = patient_results(table)
        hits, total = int(results.hit.sum()), len(results)
        if args.patient_results:
            results.insert(0, "source", "checkpoints")
            results.to_csv(args.patient_results, mode="x", index=False)
        print(f"Success@20: {hits}/{total} ({hits / total:.2%})")
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
