#!/usr/bin/env python
"""Score peptide CSV or TSV files with the iPepFound task models."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.models.imm import IMM_HEADS
from src.models.stab import STAB_S2_HEADS


def weights_dir() -> Path:
    return Path(os.environ.get("IPEPFOUND_WEIGHTS") or (REPO / "weights"))


# Per task: the weight files it needs, and how its members combine.
SPEC: dict[str, dict] = {
    "ap": {
        "needs": ["ipepfound_ap.pt"],
        "task": "EL_SA", "combine": "mean", "input": "peptide", "allele": True,
        "what": "antigen presentation; iPepFoundAP, a single checkpoint",
    },
    "bd": {
        "needs": [f"ipepfound_bd_{i}.pt" for i in range(1, 5)],
        "task": "EL_SA", "combine": "mean", "input": "peptide", "allele": True,
        "what": "pMHC binding; iPepFoundBD, 4-model mean of probabilities",
    },
    "imm": {
        "needs": IMM_HEADS,
        "task": "IMM", "combine": "imm_ensemble", "input": "peptide", "allele": True,
        "what": "immunogenicity; iPepFoundIMM, 5-model mean of probabilities",
    },
    "clv": {
        "needs": [f"ipepfound_clv_{i}.pt" for i in range(1, 3)],
        "task": "CTERM_CLEAVAGE", "combine": "mean", "input": "clv_window", "allele": False,
        "what": "C-terminal cleavage; iPepFoundCLV, 2-model mean of sigmoids",
    },
    "stab": {
        "needs": [f"ipepfound_stab_s1_{i}.pt" for i in range(1, 10)],
        "task": "STAB", "combine": "stab_hours", "input": "peptide", "allele": True,
        "what": "stability in hours; iPepFoundSTAB, 9-member mean in log1p space",
    },
    "stab_iedb": {
        "needs": STAB_S2_HEADS + ["ipepfound_stab_s1_2.pt", "ipepfound_stab_s1_9.pt"],
        "task": "STAB", "combine": "stab_iedb", "input": "peptide", "allele": True,
        "what": "stability in hours, assay-conditioned; iPepFoundSTAB, 8-member "
                "second-stage FiLM ensemble",
    },
    "tap": {
        "needs": ["ipepfound_tap.pkl"],
        "task": "TAP", "combine": "none", "input": "peptide", "allele": False,
        "what": "TAP transport; iPepFoundTAP, mean of five fold pipelines over embeddings",
    },
    "bd_bonsack": {
        "needs": [f"ipepfound_bd_clv_{i}.pt" for i in range(1, 6)],
        "task": "EL_SA", "combine": "mean", "input": "peptide", "allele": True,
        "what": "pMHC binding; iPepFoundBD, the 5-model CLV-initialized ensemble",
    },
}
EXTRAS = ("bd_bonsack",)
TASKS = [t for t in SPEC if t not in EXTRAS]
ALL_TASKS = list(SPEC)

ALLELE_TABLE = "MHC_pseudo.dat"


def _needs(task: str) -> list[str]:
    """Every file in the bundle this task needs: checkpoints, bundle members, allele table."""
    extra = [ALLELE_TABLE] if SPEC[task]["allele"] else []
    return SPEC[task]["needs"] + ["ipepfound_backbone.pt", "ipepfound_backbone.yaml"] + extra


def _missing(task: str) -> list[str]:
    w = weights_dir()
    return [f for f in _needs(task) if not (w / f).is_file()]


def _asset_issues(directory: Path, tasks=ALL_TASKS) -> dict[str, str]:
    """Check each shared asset once, without loading checkpoints or using the network."""
    from scripts.download_weights import _load_sha256, _digest

    hashes = _load_sha256()
    issues = {}
    for name in sorted({name for task in tasks for name in _needs(task)}):
        path = directory / name
        try:
            if not path.is_file():
                issues[name] = "missing"
            elif not hashes.get(name):
                issues[name] = "no pinned checksum"
            elif path.stat().st_size == 0 or _digest(path, "sha256") != hashes[name]:
                issues[name] = "checksum mismatch"
        except OSError:
            issues[name] = "unreadable"
    return issues


# Residues on each side of the C-terminal cleavage site.
CLV_UP = 6
CLV_DOWN = 4


def _window_column(df: pd.DataFrame) -> pd.Series:
    """The cleavage window, taken as given or assembled from flanks."""
    if "clv_window" in df.columns:
        return df["clv_window"].astype(str)
    if "c_flank" in df.columns:
        return (df["peptide"].astype(str).str[-CLV_UP:]
                + df["c_flank"].astype(str).str[:CLV_DOWN])
    raise SystemExit(
        "clv needs a 'clv_window' column, or 'c_flank' to build one. "
        "See the README for the expected cleavage window format.")


def _score_members(task: str, seqs: list[str], alleles: list[str], device: str,
                   batch_size: int) -> np.ndarray:
    """Return one score per model and input row."""
    from src.models.inference import CheckpointPredictor

    w, spec = weights_dir(), SPEC[task]
    out = []
    for name in spec["needs"]:
        predictor = CheckpointPredictor(str(w / name), task=spec["task"], device=device,
                                        batch_size=batch_size)
        # Average in float64 to reduce rounding error across ensemble members.
        out.append(np.asarray(predictor.predict_batch(seqs, alleles), dtype=float))
        del predictor
    return np.stack(out, axis=0)


def run_task(task: str, df: pd.DataFrame, device: str, batch_size: int | None, *,
             assay: str = "SPA", temp: float = 37.0, pad_batches: bool = True) -> dict[str, np.ndarray]:
    """Score one task in input order. Per-row assay and temperature columns take precedence."""
    spec = SPEC[task]
    if batch_size is None:
        batch_size = {"imm": 4096, "stab": 256, "stab_iedb": 256, "tap": 64}.get(task, 1024)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    seqs = (_window_column(df) if spec["input"] == "clv_window"
            else df["peptide"].astype(str)).tolist()
    alleles = (df["allele"].astype(str).tolist() if spec["allele"] else [""] * len(df))

    if task == "tap":
        from src.models.tap.inference import predict_tap
        return {"tap": np.asarray(predict_tap(seqs, device=device, batch_size=batch_size), dtype=float)}

    if task == "imm":
        from src.models.imm.inference import ImmEnsembleDeployed
        ens = ImmEnsembleDeployed(device=device, pad_batches=pad_batches).load()
        return {"imm": ens.predict(seqs, alleles, batch=batch_size)}

    if task == "stab_iedb":
        from src.models.stab.inference import predict_hours
        assays = (df["assay"].astype(str).tolist() if "assay" in df.columns else [assay] * len(df))
        temps = (pd.to_numeric(df["temperature_C"], errors="coerce").fillna(37.0).tolist()
                 if "temperature_C" in df.columns else [temp] * len(df))
        return {"stab_iedb_hours": np.asarray(
            predict_hours(seqs, alleles, assays, temps, device=device, batch=batch_size), dtype=float)}

    if task == "stab":
        from src.models.stab.ensemble import ensemble_hours
        w = weights_dir()
        frame = pd.DataFrame({"peptide": seqs, "allele": alleles})
        hours = ensemble_hours([str(w / n) for n in spec["needs"]], frame, device,
                               batch_size=batch_size)
        return {"stab_hours": np.asarray(hours, dtype=float)}

    raw = _score_members(task, seqs, alleles, device, batch_size)

    return {task: raw.mean(0)}


def _separator(path: str) -> str:
    return "\t" if Path(path).suffix.lower() in {".tsv", ".txt"} else ","


def main() -> None:
    from src.models.stab import ASSAYS

    ap = argparse.ArgumentParser(
        description="Score peptides with iPepFound.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", help="input CSV or tab-separated .tsv/.txt")
    ap.add_argument("--out", help="output CSV or tab-separated .tsv/.txt")
    ap.add_argument("--tasks", nargs="+", choices=ALL_TASKS,
                    help=f"default: {' '.join(TASKS)}; also available: "
                         f"{' '.join(t for t in ALL_TASKS if t not in TASKS)}")
    ap.add_argument("--device", default=None,
                    help="cuda or cpu; default is cuda when torch reports a GPU")
    ap.add_argument("--batch-size", type=int, help="maximum rows per model batch for every selected task")
    stab = ap.add_argument_group("stab_iedb")
    stab.add_argument("--assay", choices=ASSAYS, help="assay when the assay column is absent (default SPA)")
    stab.add_argument("--temp", type=float, help="degrees C when temperature_C is absent (default 37)")
    imm = ap.add_argument_group("imm")
    imm.add_argument("--no-pad", action="store_true",
                     help="skip IMM batch padding for speed. Scores may shift by about 1e-4")
    imm.add_argument("--imm-column", choices=("imm", "s_imm"), help="IMM output column (default imm)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true", help="check IMM head probabilities and exit")
    mode.add_argument("--list", action="store_true",
                      help="verify local assets against the bundled SHA-256 manifest")
    a = ap.parse_args()
    if a.batch_size is not None and a.batch_size < 1:
        ap.error("--batch-size must be positive")
    if a.self_test:
        if a.inp or a.out or (a.tasks and a.tasks != ["imm"]):
            ap.error("--self-test only checks IMM and takes no input or output files")
        from src.models.imm.inference import self_test
        self_test(device=a.device, pad_batches=not a.no_pad, batch=a.batch_size or 4096)
        return

    a.tasks = a.tasks or TASKS
    if (a.assay is not None or a.temp is not None) and "stab_iedb" not in a.tasks:
        ap.error("--assay and --temp require the stab_iedb task")
    if (a.no_pad or a.imm_column) and "imm" not in a.tasks:
        ap.error("--no-pad and --imm-column require the imm task")

    if a.device is None and not a.list:
        try:
            import torch
            a.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            a.device = "cpu"

    if a.list:
        w = weights_dir()
        print(f"weights: {w}\nChecking SHA-256 checksums...", flush=True)
        issues = _asset_issues(w)
        for t in ALL_TASKS:
            miss = [name for name in _needs(t) if name in issues]
            n = len(_needs(t))
            mark = "verified" if not miss else f"issues {len(miss)}"
            flag = "" if t in TASKS else "  (opt-in: pass --tasks " + t + ")"
            print(f"  {t:10s} [{mark:>9}]  {n} file(s)  {SPEC[t]['what']}{flag}")
            for m in miss[:6]:
                print(f"                {issues[m]}: {m}")
            if len(miss) > 6:
                print(f"                ... and {len(miss) - 6} more")
        if issues:
            print("\nFetch or repair assets with: python scripts/download_weights.py --all")
        return

    if not a.inp or not a.out:
        ap.error("--in and --out are required (or pass --list or --self-test)")

    df = pd.read_csv(a.inp, sep=_separator(a.inp),
                     dtype={"patient_id": str, "mutation_id": str})
    names = {"stab": "stab_hours", "stab_iedb": "stab_iedb_hours",
             "imm": a.imm_column or "imm"}
    outputs = [names.get(task, task) for task in a.tasks]
    if len(set(outputs)) != len(outputs):
        ap.error("select each task only once")
    conflicts = [col for col in outputs if col in df.columns]
    if conflicts:
        ap.error("input already contains output column(s): " + ", ".join(conflicts)
                 + ". Rename or remove these columns before scoring.")
    if "peptide" not in df.columns:
        raise SystemExit("the input table needs a 'peptide' column")
    needs_allele = [t for t in a.tasks if SPEC[t]["allele"]]
    if needs_allele and "allele" not in df.columns:
        raise SystemExit(f"these tasks need an 'allele' column: {' '.join(needs_allele)}")

    if df.empty:
        ap.error("the input table has no rows")
    required = ["peptide"] + (["allele"] if needs_allele else [])
    if "clv" in a.tasks:
        if "clv_window" not in df and "c_flank" not in df:
            ap.error("clv requires clv_window or c_flank")
        required.append("clv_window" if "clv_window" in df else "c_flank")
    out = df.copy()
    from src.models.encoders.iplm_interface import _AMINO_ACIDS, _MAX_PEP_LEN

    for column in required:
        values = df[column].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            ap.error(f"column '{column}' contains missing or empty values")
        if column != "allele":
            valid = values.str.fullmatch(f"[{_AMINO_ACIDS}{_AMINO_ACIDS.lower()}]+")
            if not valid.all():
                ap.error(f"column '{column}' must contain standard residue letters only "
                         f"({_AMINO_ACIDS}). First invalid data row: {int((~valid).idxmax()) + 1}")
            values = values.str.upper()
        df[column] = values

    if any(t != "clv" for t in a.tasks):
        minimum = 8 if "imm" in a.tasks else 1
        if not df["peptide"].str.len().between(minimum, _MAX_PEP_LEN).all():
            ap.error(f"peptide length must be {minimum}–{_MAX_PEP_LEN} residues")
    if "clv" in a.tasks:
        if "clv_window" in df:
            if not df["clv_window"].str.len().between(CLV_DOWN + 1, CLV_UP + CLV_DOWN).all():
                ap.error("clv_window must contain 1–6 upstream and 4 downstream residues")
        elif df["c_flank"].str.len().lt(CLV_DOWN).any():
            ap.error(f"c_flank must contain at least {CLV_DOWN} residues")

    blocked = {t: _missing(t) for t in a.tasks if _missing(t)}
    if blocked:
        details = "; ".join(f"{task}: {', '.join(files)}" for task, files in blocked.items())
        raise SystemExit("missing model assets: " + details
                         + "\nDownload the selected tasks with scripts/download_weights.py.")

    if needs_allele:
        from src.utils.mhc_sequences import get_mhc_db

        db = get_mhc_db()
        unknown = [a for a in df["allele"].unique() if not db.get_sequence(a, default="")]
        if unknown:
            ap.error(f"unknown allele(s): {', '.join(unknown[:8])}")

    for t, output in zip(a.tasks, outputs):
        n = len(_needs(t))
        print(f"[{t}] {SPEC[t]['what']} ({n} file{'s' if n > 1 else ''})", flush=True)
        scores = run_task(t, df, a.device, a.batch_size, assay=a.assay or "SPA",
                          temp=37.0 if a.temp is None else a.temp, pad_batches=not a.no_pad)
        out[output] = scores["imm" if t == "imm" else output]

    out.to_csv(a.out, sep=_separator(a.out), index=False)
    print(f"\nwrote {a.out}  ({len(out)} rows)")
    print("columns:", ", ".join(c for c in out.columns if c not in df.columns))


if __name__ == "__main__":
    main()
