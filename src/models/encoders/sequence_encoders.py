"""Peptide and MHC encoders that turn sequences into numerical representations.

``PeptideEncoder`` and ``MHCEncoder`` are factories returning the implementation
selected by their type argument. Every encoder maps a batch of peptide sequences
or allele names to a padded tensor plus a validity mask.
"""
import torch
import torch.nn as nn
from typing import List, Optional, Tuple
import logging

from .aa_encoders import get_encoder, AAEncoder
from .position_interpolation import patch_iplm_for_long_sequences

logger = logging.getLogger(__name__)


class PeptideEncoder(nn.Module):
    """Encode peptide sequences - factory pattern."""

    def __new__(
        cls,
        encoding_type: str = "onehot",
        embedding_dim: Optional[int] = None,
        esm2_model: str = "esm2_t6_8M",
        esm2_cache_dir: Optional[str] = None,
        esm2_frozen: bool = True,
        iplm_ckpt: Optional[str] = None,
        iplm_cfg: Optional[str] = None,
        iplm_device: str = "cuda",
        iplm_freeze_strategy: str = "all",
        iplm_random_init: bool = False,
        iplm_conditioning_layer: int = 6,
        iplm_mhc_encoding: str = "atchley",
        iplm_mhc_hidden_dim: int = 64,
        iplm_mhc_output_dim: int = 64,
        iplm_mhc_sequence_file: Optional[str] = None,
        iplm_cross_attn_heads: int = 8,
        iplm_freeze_early_layers: bool = True,
        iplm_freeze_late_layers: bool = False,
        iplm_lora_rank: int = 8,
        iplm_lora_alpha: float = 8.0,
        iplm_lora_dropout: float = 0.1,
        iplm_lora_apply_to: List[str] = None,
        iplm_lora_target_layers: List[int] = None,
        iplm_feature_layer: Optional[int] = None,
        iplm_mask_aug_prob: float = 0.0,
        use_position_interpolation: bool = False,
        iplm_position_interp_target_len: int = 15,
        iplm_freeze_epochs: int = 3,
        iplm_mhc_use_norm: bool = True,
        iplm_mhc_hvae_latent_file: Optional[str] = None,
        iplm_mhc_slot_embedding: bool = True,
    ):
        """
        Factory for peptide encoders.

        Supported `encoding_type` values:
            - onehot: One-hot encoding (21-dim)
            - atchley: Atchley factors (5-dim)
            - blosum: BLOSUM62 matrix (20-dim)
            - esm2: optional ESM-2 encoding, requires fair-esm
            - iplm: pretrained iPLM peptide language model

        `embedding_dim` optionally projects the encoding to that dimension, and
        `iplm_freeze_strategy` is "all", "none", or N for the last N layers.
        """
        if iplm_random_init and encoding_type not in ("iplm", "iplm_plain_lora"):
            raise NotImplementedError(
                f"iplm_random_init=True is not supported for encoding_type='{encoding_type}' "
                f"(only 'iplm' and 'iplm_plain_lora'); it would be silently ignored."
            )

        if encoding_type == "iplm":
            if iplm_ckpt is None or iplm_cfg is None:
                raise ValueError("iplm_ckpt and iplm_cfg required for iPLM encoder")

            from .iplm_interface import iPLMPeptideEncoder

            encoder = iPLMPeptideEncoder(
                ckpt=iplm_ckpt,
                cfg=iplm_cfg,
                device=iplm_device,
                embedding_dim=embedding_dim,
                feature_layer=iplm_feature_layer,
                mask_aug_prob=iplm_mask_aug_prob,
                pretrained=not iplm_random_init,
            )

            if use_position_interpolation:
                patch_iplm_for_long_sequences(encoder, target_len=iplm_position_interp_target_len)

            encoder._target_freeze_strategy = iplm_freeze_strategy
            encoder._freeze_epochs = iplm_freeze_epochs

            if iplm_freeze_epochs > 0:
                logger.info(f"iPLM: Starting frozen, will unfreeze at epoch {iplm_freeze_epochs}")
                for p in encoder.parameters():
                    p.requires_grad_(False)
            else:
                if iplm_freeze_strategy == "all":
                    for p in encoder.parameters():
                        p.requires_grad_(False)
                elif iplm_freeze_strategy == "none":
                    for p in encoder.parameters():
                        p.requires_grad_(True)
                elif isinstance(iplm_freeze_strategy, int):
                    for p in encoder.parameters():
                        p.requires_grad_(False)
                    N = iplm_freeze_strategy
                    layers = list(encoder._model.encoder.transformer.layers)
                    for layer in layers[-N:]:
                        for p in layer.parameters():
                            p.requires_grad_(True)
                    for p in encoder._model.encoder.norm_out.parameters():
                        p.requires_grad_(True)

            return encoder

        elif encoding_type in ("iplm_conditioned", "iplm_input_mhc",
                               "iplm_lora", "iplm_plain_lora"):
            raise NotImplementedError(
                f"Unsupported peptide encoder '{encoding_type}'. Use 'iplm' for a "
                "peptide-only encoder, or 'iplm_imm' for the MHC-conditioned attention pool."
            )
        else:
            return super().__new__(StandardPeptideEncoder)


class StandardPeptideEncoder(PeptideEncoder):
    """Encode peptides with residue features or optional ESM-2 embeddings."""

    def __init__(
        self,
        encoding_type: str = "onehot",
        embedding_dim: Optional[int] = None,
        esm2_model: str = "esm2_t6_8M",
        esm2_cache_dir: Optional[str] = None,
        esm2_frozen: bool = True,
        # iPLM args below are accepted for signature compatibility and ignored.
        iplm_ckpt: Optional[str] = None,
        iplm_cfg: Optional[str] = None,
        iplm_device: str = "cuda",
        iplm_freeze_strategy: str = "all",
        iplm_random_init: bool = False,
        iplm_conditioning_layer: int = 6,
        iplm_mhc_encoding: str = "atchley",
        iplm_mhc_hidden_dim: int = 64,
        iplm_mhc_output_dim: int = 64,
        iplm_mhc_sequence_file: Optional[str] = None,
        iplm_cross_attn_heads: int = 8,
        iplm_freeze_early_layers: bool = True,
        iplm_freeze_late_layers: bool = False,
        iplm_lora_rank: int = 8,
        iplm_lora_alpha: float = 8.0,
        iplm_lora_dropout: float = 0.1,
        iplm_lora_apply_to: List[str] = None,
        iplm_lora_target_layers: List[int] = None,
        iplm_feature_layer: Optional[int] = None,
        iplm_mask_aug_prob: float = 0.15,
        iplm_mhc_use_norm: bool = True,
        iplm_mhc_hvae_latent_file: Optional[str] = None,
        iplm_mhc_slot_embedding: bool = True,
        # Absorbs any further iPLM-only kwargs forwarded by the factory.
        **kwargs,
    ):
        """
        Build an encoder for `encoding_type`.

        `embedding_dim`, if given, adds a linear projection to that dimension.
        """
        super().__init__()

        self.encoding_type = encoding_type
        self.embedding_dim = embedding_dim

        if encoding_type == "esm2":
            try:
                import esm
                self.esm2_model, self.esm2_alphabet = self._load_esm2(esm2_model)
                self.esm2_batch_converter = self.esm2_alphabet.get_batch_converter()
                self.encoding_dim = self.esm2_model.embed_dim

                if esm2_frozen:
                    for param in self.esm2_model.parameters():
                        param.requires_grad = False
                    self.esm2_model.eval()

                logger.info(f"Loaded ESM2 model: {esm2_model}, dim={self.encoding_dim}, frozen={esm2_frozen}")
            except ImportError:
                raise ImportError("Please install fair-esm to use ESM2 encoding: pip install fair-esm")
        else:
            self.aa_encoder = get_encoder(encoding_type)
            self.encoding_dim = self.aa_encoder.encoding_dim
            logger.info(f"Using {encoding_type} encoding, dim={self.encoding_dim}")

        if embedding_dim is not None and embedding_dim != self.encoding_dim:
            self.projection = nn.Linear(self.encoding_dim, embedding_dim)
            self.output_dim = embedding_dim
        else:
            self.projection = None
            self.output_dim = self.encoding_dim

    def _load_esm2(self, model_name: str):
        """Load ESM2 model."""
        import esm

        if model_name == "esm2_t6_8M":
            model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        elif model_name == "esm2_t12_35M":
            model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
        elif model_name == "esm2_t33_650M":
            model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        else:
            raise ValueError(f"Unknown ESM2 model: {model_name}")

        return model, alphabet

    def forward(self, sequences: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode peptide sequences.

        Args:
            sequences: List of peptide sequences

        Returns:
            encoded: Tensor of shape (batch_size, max_seq_len, encoding_dim)
            mask: Boolean tensor (batch_size, max_seq_len), True for valid positions
        """
        if self.encoding_type == "esm2":
            encoded, mask = self._encode_esm2(sequences)
        else:
            encoded = self.aa_encoder.encode_batch(sequences)
            mask = self.aa_encoder.get_padding_mask(sequences)

        if hasattr(self, 'projection') and self.projection is not None:
            device = next(self.projection.parameters()).device
        else:
            device = encoded.device

        encoded = encoded.to(device)
        mask = mask.to(device)

        if self.projection is not None:
            encoded = self.projection(encoded)

        return encoded, mask

    def _encode_esm2(self, sequences: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode sequences using ESM2."""
        data = [("seq", seq) for seq in sequences]
        batch_labels, batch_strs, batch_tokens = self.esm2_batch_converter(data)

        device = next(self.esm2_model.parameters()).device
        batch_tokens = batch_tokens.to(device)

        with torch.no_grad() if not self.training else torch.enable_grad():
            results = self.esm2_model(batch_tokens, repr_layers=[self.esm2_model.num_layers])
            embeddings = results["representations"][self.esm2_model.num_layers]

        # [:, 1:-1] drops the BOS and EOS tokens ESM2 adds.
        embeddings = embeddings[:, 1:-1, :]
        mask = batch_tokens[:, 1:-1] != self.esm2_alphabet.padding_idx

        return embeddings, mask


class MHCEncoder(nn.Module):
    """Encode MHC alleles - factory pattern."""

    def __new__(
        cls,
        encoder_type: str = "pseudo_sequence",
        sequence_file: Optional[str] = None,
        encoding_type: str = "onehot",
        embedding_dim: Optional[int] = None,
        vocab_size: int = 1000,
        esm2_model: str = "esm2_t6_8M",
        esm2_cache_dir: Optional[str] = None,
        esm2_frozen: bool = True,
        hvae_latent_file: Optional[str] = None,
    ):
        """
        Factory for MHC encoders.

        Supported `encoder_type` values:
            - pseudo_sequence: MHC pseudo-sequences with AA encoding
            - learned_embedding: learned per-allele embeddings
        """
        if encoder_type == "hvae":
            raise NotImplementedError(
                "Unsupported MHC encoder 'hvae'. Use type='pseudo_sequence' with "
                "encoding_type='atchley'."
            )
        else:
            return super().__new__(StandardMHCEncoder)


class StandardMHCEncoder(MHCEncoder):
    """MHC encoder for the pseudo_sequence and learned_embedding types."""

    def __init__(
        self,
        encoder_type: str = "pseudo_sequence",
        sequence_file: Optional[str] = None,
        encoding_type: str = "onehot",
        embedding_dim: Optional[int] = None,
        vocab_size: int = 1000,
        esm2_model: str = "esm2_t6_8M",
        esm2_cache_dir: Optional[str] = None,
        esm2_frozen: bool = True,
        # Accepted for signature compatibility and ignored.
        hvae_latent_file: Optional[str] = None,
    ):
        """
        Build an MHC encoder of type `encoder_type`.

        `embedding_dim`, if given, adds a linear projection to that dimension.
        """
        super().__init__()

        self.encoder_type = encoder_type

        if encoder_type == "pseudo_sequence":
            from ...utils.mhc_sequences import get_mhc_db
            self.mhc_db = get_mhc_db(sequence_file)

            self.sequence_encoder = PeptideEncoder(
                encoding_type=encoding_type,
                embedding_dim=None,  # Don't project in sequence_encoder
                esm2_model=esm2_model,
                esm2_cache_dir=esm2_cache_dir,
                esm2_frozen=esm2_frozen
            )
            self.encoding_dim = self.sequence_encoder.output_dim

        elif encoder_type == "learned_embedding":
            self.encoding_dim = embedding_dim if embedding_dim else 128
            self.allele_embedding = nn.Embedding(vocab_size, self.encoding_dim)
            self.allele_to_idx = {}
            self.next_idx = 0
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        if embedding_dim is not None and embedding_dim != self.encoding_dim:
            self.projection = nn.Linear(self.encoding_dim, embedding_dim)
            self.output_dim = embedding_dim
        else:
            self.projection = None
            self.output_dim = self.encoding_dim

        logger.info(
            f"StandardMHCEncoder: type={encoder_type}, "
            f"encoding_dim={self.encoding_dim}, output_dim={self.output_dim}"
        )

    def forward(self, alleles: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode MHC alleles.

        Args:
            alleles: List of allele names

        Returns:
            encoded: Tensor of shape (batch_size, seq_len, output_dim)
            mask: Boolean tensor (batch_size, seq_len)
        """
        if self.encoder_type == "pseudo_sequence":
            sequences = []
            for allele in alleles:
                seq = self.mhc_db.get_sequence(allele)
                if seq is None:
                    raise ValueError(f"Unknown allele: {allele!r}")
                sequences.append(seq)

            encoded, mask = self.sequence_encoder(sequences)

        elif self.encoder_type == "learned_embedding":
            indices = []
            for allele in alleles:
                if allele not in self.allele_to_idx:
                    self.allele_to_idx[allele] = self.next_idx
                    self.next_idx += 1
                    if self.next_idx >= self.allele_embedding.num_embeddings:
                        logger.warning(f"Exceeded vocabulary size, reusing index 0 for {allele}")
                        self.allele_to_idx[allele] = 0
                indices.append(self.allele_to_idx[allele])

            indices = torch.tensor(indices, dtype=torch.long)
            if self.allele_embedding.weight.device != indices.device:
                indices = indices.to(self.allele_embedding.weight.device)

            embeddings = self.allele_embedding(indices)

            # Served as a length-1 sequence: (B, 1, embedding_dim).
            encoded = embeddings.unsqueeze(1)
            mask = torch.ones(encoded.shape[0], 1, dtype=torch.bool, device=encoded.device)

        if hasattr(self, 'projection') and self.projection is not None:
            device = next(self.projection.parameters()).device
        else:
            device = encoded.device

        encoded = encoded.to(device)
        mask = mask.to(device)

        if self.projection is not None:
            encoded = self.projection(encoded)

        return encoded, mask
