"""
Amino acid encoding schemes: one-hot, Atchley factors, BLOSUM62.
"""
import torch
import numpy as np
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


# Standard amino acids
AMINO_ACIDS = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L',
               'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y', 'X']

# Atchley factors: 5 physicochemical properties
# Source: Atchley et al. (2005) PNAS
ATCHLEY_FACTORS = {
    'A': [-0.591, -1.302, -0.733,  1.570, -0.146],
    'C': [-1.343,  0.465, -0.862, -1.020, -0.255],
    'D': [ 1.050,  0.302, -3.656, -0.259, -3.242],
    'E': [ 1.357, -1.453,  1.477,  0.113, -0.837],
    'F': [-1.006, -0.590,  1.891, -0.397,  0.412],
    'G': [-0.384,  1.652,  1.330,  1.045,  2.064],
    'H': [ 0.336, -0.417, -1.673, -1.474, -0.078],
    'I': [-1.239, -0.547,  2.131,  0.393,  0.816],
    'K': [ 1.831, -0.561,  0.533, -0.277,  1.648],
    'L': [-1.019, -0.987, -1.505,  1.266, -0.912],
    'M': [-0.663, -1.524,  2.219, -1.005,  1.212],
    'N': [ 0.945,  0.828,  1.299, -0.169,  0.933],
    'P': [ 0.189,  2.081, -1.628,  0.421, -1.392],
    'Q': [ 0.931, -0.179, -3.005, -0.503, -1.853],
    'R': [ 1.538, -0.055,  1.502,  0.440,  2.897],
    'S': [-0.228,  1.399, -4.760,  0.670, -2.647],
    'T': [-0.032,  0.326,  2.213,  0.908,  1.313],
    'V': [-1.337, -0.279, -0.544,  1.242, -1.262],
    'W': [-0.595,  0.009,  0.672, -2.128, -0.184],
    'Y': [ 0.260,  0.830,  3.097, -0.838,  1.512],
    'X': [ 0.000,  0.000,  0.000,  0.000,  0.000],  # Unknown
}

# BLOSUM62 matrix
BLOSUM62 = {
    'A': [ 4, 0,-2,-1,-2, 0,-2,-1,-1,-1,-1,-2,-1,-1,-1, 1, 0, 0,-3,-2],
    'C': [ 0, 9,-3,-4,-2,-3,-3,-1,-3,-1,-1,-3,-3,-3,-3,-1,-1,-1,-2,-2],
    'D': [-2,-3, 6, 2,-3,-1,-1,-3,-1,-4,-3, 1,-1, 0,-2, 0,-1,-3,-4,-3],
    'E': [-1,-4, 2, 5,-3,-2, 0,-3, 1,-3,-2, 0,-1, 2, 0, 0,-1,-2,-3,-2],
    'F': [-2,-2,-3,-3, 6,-3,-1, 0,-3, 0, 0,-3,-4,-3,-3,-2,-2,-1, 1, 3],
    'G': [ 0,-3,-1,-2,-3, 6,-2,-4,-2,-4,-3, 0,-2,-2,-2, 0,-2,-3,-2,-3],
    'H': [-2,-3,-1, 0,-1,-2, 8,-3,-1,-3,-2, 1,-2, 0, 0,-1,-2,-3,-2, 2],
    'I': [-1,-1,-3,-3, 0,-4,-3, 4,-3, 2, 1,-3,-3,-3,-3,-2,-1, 3,-3,-1],
    'K': [-1,-3,-1, 1,-3,-2,-1,-3, 5,-2,-1, 0,-1, 1, 2, 0,-1,-2,-3,-2],
    'L': [-1,-1,-4,-3, 0,-4,-3, 2,-2, 4, 2,-3,-3,-2,-2,-2,-1, 1,-2,-1],
    'M': [-1,-1,-3,-2, 0,-3,-2, 1,-1, 2, 5,-2,-2, 0,-1,-1,-1, 1,-1,-1],
    'N': [-2,-3, 1, 0,-3, 0, 1,-3, 0,-3,-2, 6,-2, 0, 0, 1, 0,-3,-4,-2],
    'P': [-1,-3,-1,-1,-4,-2,-2,-3,-1,-3,-2,-2, 7,-1,-2,-1,-1,-2,-4,-3],
    'Q': [-1,-3, 0, 2,-3,-2, 0,-3, 1,-2, 0, 0,-1, 5, 1, 0,-1,-2,-2,-1],
    'R': [-1,-3,-2, 0,-3,-2, 0,-3, 2,-2,-1, 0,-2, 1, 5,-1,-1,-3,-3,-2],
    'S': [ 1,-1, 0, 0,-2, 0,-1,-2, 0,-2,-1, 1,-1, 0,-1, 4, 1,-2,-3,-2],
    'T': [ 0,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1, 0,-1,-1,-1, 1, 5, 0,-2,-2],
    'V': [ 0,-1,-3,-2,-1,-3,-3, 3,-2, 1, 1,-3,-2,-2,-3,-2, 0, 4,-3,-1],
    'W': [-3,-2,-4,-3, 1,-2,-2,-3,-3,-2,-1,-4,-4,-2,-3,-3,-2,-3,11, 2],
    'Y': [-2,-2,-3,-2, 3,-3, 2,-1,-2,-1,-1,-2,-3,-1,-2,-2,-2,-1, 2, 7],
    'X': [ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
}


class AAEncoder:
    """Base class for amino acid encoders."""

    def __init__(self):
        self.amino_acids = AMINO_ACIDS
        self.aa_to_idx = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}
        self.encoding_dim = self.get_encoding_dim()

    def get_encoding_dim(self) -> int:
        """Get the dimension of encoded representation."""
        raise NotImplementedError

    def encode_sequence(self, sequence: str) -> torch.Tensor:
        """
        Encode a sequence of amino acids.

        Args:
            sequence: Amino acid sequence string

        Returns:
            Tensor of shape (seq_len, encoding_dim)
        """
        raise NotImplementedError

    def encode_batch(self, sequences: List[str]) -> torch.Tensor:
        """
        Encode a batch of sequences with padding.

        Args:
            sequences: List of amino acid sequences

        Returns:
            Tensor of shape (batch_size, max_seq_len, encoding_dim)
        """
        max_len = max(len(seq) for seq in sequences)
        batch_size = len(sequences)

        # Initialize with zeros (padding)
        encoded = torch.zeros(batch_size, max_len, self.encoding_dim)

        for i, seq in enumerate(sequences):
            seq_encoded = self.encode_sequence(seq)
            encoded[i, :len(seq)] = seq_encoded

        return encoded

    def get_padding_mask(self, sequences: List[str]) -> torch.Tensor:
        """
        Get padding mask for sequences.

        Args:
            sequences: List of amino acid sequences

        Returns:
            Boolean tensor of shape (batch_size, max_seq_len)
            True for valid positions, False for padding
        """
        max_len = max(len(seq) for seq in sequences)
        batch_size = len(sequences)

        mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
        for i, seq in enumerate(sequences):
            mask[i, :len(seq)] = True

        return mask


class OneHotEncoder(AAEncoder):
    """One-hot encoding of amino acids."""

    def get_encoding_dim(self) -> int:
        return len(self.amino_acids)

    def encode_sequence(self, sequence: str) -> torch.Tensor:
        """One-hot encode a sequence."""
        seq_len = len(sequence)
        encoded = torch.zeros(seq_len, self.encoding_dim)

        for i, aa in enumerate(sequence.upper()):
            if aa in self.aa_to_idx:
                encoded[i, self.aa_to_idx[aa]] = 1.0
            else:
                # Unknown amino acid -> use 'X'
                encoded[i, self.aa_to_idx['X']] = 1.0

        return encoded


class AtchleyEncoder(AAEncoder):
    """Atchley factor encoding of amino acids."""

    def get_encoding_dim(self) -> int:
        return 5  # 5 physicochemical properties

    def encode_sequence(self, sequence: str) -> torch.Tensor:
        """Encode sequence with Atchley factors."""
        seq_len = len(sequence)
        encoded = torch.zeros(seq_len, self.encoding_dim)

        for i, aa in enumerate(sequence.upper()):
            if aa in ATCHLEY_FACTORS:
                encoded[i] = torch.tensor(ATCHLEY_FACTORS[aa])
            else:
                # Unknown amino acid -> use 'X' (zeros)
                encoded[i] = torch.tensor(ATCHLEY_FACTORS['X'])

        return encoded


class BLOSUMEncoder(AAEncoder):
    """BLOSUM62 matrix encoding of amino acids."""

    def get_encoding_dim(self) -> int:
        return len(self.amino_acids)

    def encode_sequence(self, sequence: str) -> torch.Tensor:
        """Encode sequence with BLOSUM62."""
        seq_len = len(sequence)
        encoded = torch.zeros(seq_len, self.encoding_dim)

        for i, aa in enumerate(sequence.upper()):
            if aa in BLOSUM62:
                encoded[i] = torch.tensor(BLOSUM62[aa], dtype=torch.float32)
            else:
                # Unknown amino acid -> use 'X' (zeros)
                encoded[i] = torch.tensor(BLOSUM62['X'], dtype=torch.float32)

        return encoded


def get_encoder(encoding_type: str = "onehot") -> AAEncoder:
    """Factory function to get encoder."""
    if encoding_type == "onehot":
        return OneHotEncoder()
    elif encoding_type == "atchley":
        return AtchleyEncoder()
    elif encoding_type == "blosum":
        return BLOSUMEncoder()
    else:
        raise ValueError(f"Unknown encoding type: {encoding_type}")
