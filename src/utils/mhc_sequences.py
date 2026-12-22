"""
MHC sequence utilities - load pseudo-sequences and handle allele naming.
"""
import os
import re
from pathlib import Path
from typing import Dict, Optional
import logging
from mhcnames import normalize_allele_name

logger = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[2]

# MHC_pseudo.dat maps each allele to its 34-residue contact pseudo-sequence and is required by
# every allele-dependent head. It is looked up, highest priority first:
#   IPEPFOUND_MHC_PSEUDO                 explicit override of this one file
#   ${IPEPFOUND_WEIGHTS} placeholder     expanded, falling back to <repo>/weights
#   the configured path, if it exists    a relative path is also tried under <repo>
#   <weights dir>/MHC_pseudo.dat         the published weights bundle
_WEIGHTS_ENV = "IPEPFOUND_WEIGHTS"
_PSEUDO_ENV = "IPEPFOUND_MHC_PSEUDO"
PSEUDO_BASENAME = "MHC_pseudo.dat"
DEFAULT_PSEUDO_FILE = "${IPEPFOUND_WEIGHTS}/" + PSEUDO_BASENAME


def weights_dir() -> str:
    """The published weights bundle: $IPEPFOUND_WEIGHTS if set, else <repo>/weights."""
    return os.environ.get(_WEIGHTS_ENV) or str(_REPO / "weights")


def bundled_pseudo_file() -> str:
    """Path of the allele table inside the weights bundle."""
    return str(Path(weights_dir()) / PSEUDO_BASENAME)


def _resolve_pseudo_file(sequence_file: str) -> str:
    """Resolve the MHC pseudo-sequence file path."""
    override = os.environ.get(_PSEUDO_ENV)
    if override:
        return override

    sequence_file = sequence_file or DEFAULT_PSEUDO_FILE
    if "$" in sequence_file:
        bundle = weights_dir()
        sequence_file = sequence_file.replace("${" + _WEIGHTS_ENV + "}", bundle)
        sequence_file = sequence_file.replace("$" + _WEIGHTS_ENV, bundle)
        sequence_file = os.path.expandvars(sequence_file)

    p = Path(sequence_file)
    if p.exists():
        return str(p)
    if not p.is_absolute():
        candidate = _REPO / p
        if candidate.exists():
            return str(candidate)
    return bundled_pseudo_file()


class MHCSequenceDB:
    """Database for MHC allele sequences."""

    def __init__(self, sequence_file: str = DEFAULT_PSEUDO_FILE):
        """Load MHC pseudo-sequences.

        Args:
            sequence_file: Path to MHC_pseudo.dat. A relative path that does not exist under
                the current working directory is resolved against the repo root, then against
                the published weights bundle.
        """
        self.sequence_file = _resolve_pseudo_file(sequence_file)
        self.allele_to_sequence: Dict[str, str] = {}
        self._load_sequences()

    def _load_sequences(self):
        """Load sequences from file."""
        if not os.path.exists(self.sequence_file):
            raise FileNotFoundError(
                f"MHC pseudo-sequence file not found: {self.sequence_file}\n"
                "  Download the table with any task, for example\n"
                "    python scripts/download_weights.py --task ap\n"
                "  Or set IPEPFOUND_MHC_PSEUDO to the path of your MHC_pseudo.dat file."
            )

        with open(self.sequence_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                if len(parts) >= 2:
                    allele = parts[0]
                    sequence = parts[1]

                    allele_normalized = self.normalize_allele(allele)
                    self.allele_to_sequence[allele_normalized] = sequence

        if not self.allele_to_sequence:
            raise ValueError(
                f"MHC pseudo-sequence file parsed to zero alleles: {self.sequence_file}"
            )

        logger.info(f"Loaded {len(self.allele_to_sequence)} MHC sequences from {self.sequence_file}")

    @staticmethod
    def normalize_allele(allele: str) -> str:
        """
        Normalize allele names to consistent format.

        Examples:
            HLA-A*02:01 -> HLA-A*02:01
            HLA-A0201   -> HLA-A*02:01
            A*02:01     -> HLA-A*02:01
            A0201       -> HLA-A*02:01
            H-2-Kb      -> H-2-Kb
            HLA-A3/11   -> HLA-A*03:11
        """
        try:
            allele = normalize_allele_name(allele)
        except:
            pass
        allele = allele.strip().replace(" ", "")

        # Mouse and bovine names pass through unchanged.
        if allele.startswith(("H-2-", "BoLA-")):
            return allele

        if not allele.startswith("HLA-"):
            if allele.startswith(("A", "B", "C", "E", "G")):
                allele = "HLA-" + allele
            else:
                return allele

        core = allele[4:]

        if re.match(r"^[A-Z]\*\d{2}:\d{2}$", core):
            return allele

        m = re.match(r"^([A-Z])0*(\d{2})(\d{2})$", core)
        if m:
            return f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}"

        m = re.match(r"^([A-Z])\*(\d{2})(\d{2})$", core)
        if m:
            return f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}"

        return allele

    def get_sequence(self, allele: str, default: Optional[str] = None) -> Optional[str]:
        """Get the pseudo-sequence for an allele, or `default` if it is not in the table."""
        allele_normalized = self.normalize_allele(allele)

        if allele_normalized in self.allele_to_sequence:
            return self.allele_to_sequence[allele_normalized]

        if allele_normalized.startswith('HLA-'):
            alt = 'HLA' + allele_normalized[4:]
            if alt in self.allele_to_sequence:
                return self.allele_to_sequence[alt]

        if allele_normalized.startswith('HLA') and not allele_normalized.startswith('HLA-'):
            alt = 'HLA-' + allele_normalized[3:]
            if alt in self.allele_to_sequence:
                return self.allele_to_sequence[alt]

        if default is None:
            logger.warning(f"Sequence not found for allele: {allele} (normalized: {allele_normalized})")

        return default

    def has_sequence(self, allele: str) -> bool:
        """Check if sequence exists for allele."""
        return self.get_sequence(allele) is not None

    def get_all_alleles(self):
        """Get all available alleles."""
        return list(self.allele_to_sequence.keys())


_mhc_db: Optional[MHCSequenceDB] = None


def get_mhc_db(sequence_file: str = DEFAULT_PSEUDO_FILE) -> MHCSequenceDB:
    """Get or create global MHC sequence database."""
    global _mhc_db
    if _mhc_db is None:
        _mhc_db = MHCSequenceDB(sequence_file)
    return _mhc_db
