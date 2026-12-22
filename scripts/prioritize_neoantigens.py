"""Reproduce the manuscript's per-patient shortlist rule on pre-scored candidates.

    python scripts/prioritize_neoantigens.py --in examples/neoantigen_candidates.csv --out prioritized_neoantigens.csv

Each input row contains patient_id, mutation_id, ap and imm. The legacy
names s_ap and s_imm are also accepted and are used in the output.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

SHORTLIST_SIZE = 20
TRIM = 3 * SHORTLIST_SIZE
TAIL_BUDGET = 1


def select(s_ap: np.ndarray, s_imm: np.ndarray, size: int = SHORTLIST_SIZE,
           trim: int = TRIM, tail: int = TAIL_BUDGET) -> tuple[np.ndarray, np.ndarray]:
    """Select by presentation first, then by the geometric mean of both ranks."""
    if size < 1 or trim < size or not 0 <= tail <= size:
        raise ValueError("Require 0 <= tail <= size <= trim and size >= 1")
    if len(s_ap) != len(s_imm) or not np.isfinite(s_ap).all() or not np.isfinite(s_imm).all():
        raise ValueError("Each candidate needs two finite scores")
    order = np.argsort(-s_ap, kind="stable")
    n = min(trim, len(order))
    keep = min(size - tail, n)
    pool = np.arange(keep, n)
    if len(pool) == 0:
        return order[:min(size, len(order))], np.empty(0, dtype=int)
    rank_ap = np.arange(1, len(pool) + 1, dtype=float)
    rank_imm = np.empty(len(pool), dtype=float)
    imm = s_imm[order[pool]]
    rank_imm[np.argsort(-imm, kind="stable")] = np.arange(1, len(pool) + 1)
    winners = pool[np.argsort(np.sqrt(rank_ap * rank_imm), kind="stable")][:tail]
    return order[:keep], order[winners]


def shortlist(df: pd.DataFrame, size: int = SHORTLIST_SIZE, trim: int = TRIM,
              tail: int = TAIL_BUDGET) -> pd.DataFrame:
    """Shortlist every patient in `df`, one row per chosen mutation."""
    for col in ("patient_id", "mutation_id"):
        if col not in df.columns:
            raise SystemExit(f"input is missing the {col!r} column")
    aliases = {}
    for name in ("ap", "imm"):
        legacy = f"s_{name}"
        if name in df and legacy in df:
            raise ValueError(f"Ambiguous scores: supply only one of {name!r} and {legacy!r}")
        if name not in df and legacy not in df:
            raise ValueError(f"Missing score: supply {name!r} or {legacy!r}")
        aliases[name] = legacy
    df = df.rename(columns=aliases)
    for col in ("patient_id", "mutation_id"):
        if df[col].isna().any() or df[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing {col}")
    for col in ("s_ap", "s_imm"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if not np.isfinite(df[col]).all():
            raise ValueError(f"{col} must contain finite numbers")
    per_mutation = (df.groupby(["patient_id", "mutation_id"], as_index=False, sort=False)
                      .agg(s_ap=("s_ap", "max"), s_imm=("s_imm", "max")))
    out = []
    for patient, g in per_mutation.groupby("patient_id", sort=True):
        g = g.reset_index(drop=True)
        head, won = select(g.s_ap.to_numpy(), g.s_imm.to_numpy(), size, trim, tail)
        chosen = g.iloc[np.concatenate([head, won])].copy()
        chosen["slot"] = np.arange(1, len(chosen) + 1)
        chosen["entered_on"] = ["presentation"] * len(head) + ["tail_rule"] * len(won)
        out.append(chosen)
    if not out:
        raise SystemExit("input has no rows")
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=SHORTLIST_SIZE)
    ap.add_argument("--trim", type=int, default=TRIM)
    ap.add_argument("--tail", type=int, default=TAIL_BUDGET)
    a = ap.parse_args()
    try:
        sep = "\t" if a.inp.lower().endswith((".tsv", ".txt")) else ","
        df = pd.read_csv(a.inp, sep=sep, dtype={"patient_id": str, "mutation_id": str})
        res = shortlist(df, a.size, a.trim, a.tail)
    except ValueError as exc:
        ap.error(str(exc))
    res.to_csv(a.out, index=False)
    n_patients = res.patient_id.nunique()
    n_tail = int((res.entered_on == "tail_rule").sum())
    print(f"{len(res)} mutations across {n_patients} patient(s); "
          f"{n_tail} entered on the tail rule -> {a.out}")


if __name__ == "__main__":
    main()
