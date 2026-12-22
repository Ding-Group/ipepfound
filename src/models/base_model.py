"""
Peptide-MHC models: a two-tower BaseModel and a shared-trunk MultiTaskModel.

Both accept sequence encoders, which return (B, L, D), and pooled encoders, which
return (B, D) and are treated as a length-1 sequence by the cross-attention path.
"""
import torch
import torch.nn as nn
from typing import List, Optional, Dict, Union, Tuple

from .encoders.sequence_encoders import PeptideEncoder, MHCEncoder
from .embedders.sequence_embedders import get_embedder
from .interaction import get_interaction_module
from .heads import ClassificationHead, MultiTaskHead
from .attention import CrossAttention, SequencePooling


class BaseModel(nn.Module):
    """Single-task peptide-MHC binding prediction model with SSL encoder support."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.use_cross_attention = getattr(config, 'use_cross_attention', False)

        self.peptide_encoder = PeptideEncoder(
            encoding_type=config.peptide_encoder.type,
            embedding_dim=config.peptide_encoder.embedding_dim,
            esm2_model=config.peptide_encoder.esm2_model,
            esm2_cache_dir=config.peptide_encoder.esm2_cache_dir,
            esm2_frozen=config.peptide_encoder.esm2_frozen,
            iplm_ckpt=getattr(config.peptide_encoder, 'iplm_ckpt', None),
            iplm_cfg=getattr(config.peptide_encoder, 'iplm_cfg', None),
            iplm_device=getattr(config.peptide_encoder, 'iplm_device', 'cuda'),
            iplm_freeze_strategy=getattr(config.peptide_encoder, 'iplm_freeze_strategy', 'all'),
            iplm_random_init=getattr(config.peptide_encoder, 'iplm_random_init', False),

            iplm_conditioning_layer=getattr(config.peptide_encoder, 'iplm_conditioning_layer', 6),
            iplm_mhc_encoding=getattr(config.peptide_encoder, 'iplm_mhc_encoding', 'atchley'),
            iplm_mhc_hidden_dim=getattr(config.peptide_encoder, 'iplm_mhc_hidden_dim', 64),
            iplm_mhc_output_dim=getattr(config.peptide_encoder, 'iplm_mhc_output_dim', 64),
            iplm_mhc_sequence_file=getattr(config.peptide_encoder, 'iplm_mhc_sequence_file', None),
            iplm_cross_attn_heads=getattr(config.peptide_encoder, 'iplm_cross_attn_heads', 8),
            iplm_freeze_early_layers=getattr(config.peptide_encoder, 'iplm_freeze_early_layers', True),
            iplm_freeze_late_layers=getattr(config.peptide_encoder, 'iplm_freeze_late_layers', False),

            iplm_lora_rank=getattr(config.peptide_encoder, 'iplm_lora_rank', 8),
            iplm_lora_alpha=getattr(config.peptide_encoder, 'iplm_lora_alpha', 8.0),
            iplm_lora_dropout=getattr(config.peptide_encoder, 'iplm_lora_dropout', 0.1),
            iplm_lora_apply_to=getattr(config.peptide_encoder, 'iplm_lora_apply_to', None),
            iplm_lora_target_layers=getattr(config.peptide_encoder, 'iplm_lora_target_layers', None),

            iplm_feature_layer=getattr(config.peptide_encoder, "iplm_feature_layer", None),
            iplm_mask_aug_prob=getattr(config.peptide_encoder, "iplm_mask_aug_prob", 0.15),
            iplm_freeze_epochs=getattr(config.peptide_encoder, "iplm_freeze_epochs", 0),

            iplm_mhc_use_norm=getattr(config.peptide_encoder, 'iplm_mhc_use_norm', True),
            iplm_mhc_hvae_latent_file=getattr(config.mhc_encoder, 'hvae_latent_file', None),
            iplm_mhc_slot_embedding=getattr(config.peptide_encoder, 'iplm_mhc_slot_embedding', True),
        )

        if config.peptide_encoder.type in ("iplm_conditioned", "iplm_lora",
                                          "iplm_input_mhc"):
            raise NotImplementedError(
                f"Unsupported peptide encoder '{config.peptide_encoder.type}'. "
                "Use 'iplm' or 'iplm_imm'."
            )
        else:
            self.use_conditioned_architecture = False

            self.mhc_encoder = MHCEncoder(
                encoder_type=config.mhc_encoder.type,
                sequence_file=config.mhc_encoder.sequence_file,
                encoding_type=config.mhc_encoder.encoding_type,
                embedding_dim=config.mhc_encoder.embedding_dim,
                vocab_size=config.mhc_encoder.vocab_size,
                esm2_model=config.mhc_encoder.esm2_model,
                esm2_cache_dir=config.mhc_encoder.esm2_cache_dir,
                esm2_frozen=config.mhc_encoder.esm2_frozen,
                hvae_latent_file=getattr(config.mhc_encoder, 'hvae_latent_file', None),
            )

            # A pooled MHC encoder returns (B, D) instead of a sequence.
            self.mhc_is_pooled = config.mhc_encoder.type == "hvae"

            pool_in_embedder = not self.use_cross_attention

            peptide_embedder_config = {
                'hidden_dims': config.peptide_embedder.hidden_dims,
                'dropout': config.peptide_embedder.dropout,
                'use_batch_norm': config.use_batch_norm,
                'cnn_kernel_sizes': config.peptide_embedder.cnn_kernel_sizes,
                'cnn_num_filters': config.peptide_embedder.cnn_num_filters,
                'lstm_hidden_dim': config.peptide_embedder.lstm_hidden_dim,
                'lstm_num_layers': config.peptide_embedder.lstm_num_layers,
                'lstm_bidirectional': config.peptide_embedder.lstm_bidirectional,
                'transformer_num_layers': config.peptide_embedder.transformer_num_layers,
                'transformer_num_heads': config.peptide_embedder.transformer_num_heads,
                'transformer_ff_dim': config.peptide_embedder.transformer_ff_dim,
                'pool': pool_in_embedder,
            }

            mhc_embedder_config = {
                'hidden_dims': config.mhc_embedder.hidden_dims,
                'dropout': config.mhc_embedder.dropout,
                'use_batch_norm': config.use_batch_norm,
                'cnn_kernel_sizes': getattr(config.mhc_embedder, 'cnn_kernel_sizes', config.peptide_embedder.cnn_kernel_sizes),
                'cnn_num_filters': getattr(config.mhc_embedder, 'cnn_num_filters', config.peptide_embedder.cnn_num_filters),
                'lstm_hidden_dim': getattr(config.mhc_embedder, 'lstm_hidden_dim', config.peptide_embedder.lstm_hidden_dim),
                'lstm_num_layers': getattr(config.mhc_embedder, 'lstm_num_layers', config.peptide_embedder.lstm_num_layers),
                'lstm_bidirectional': getattr(config.mhc_embedder, 'lstm_bidirectional', config.peptide_embedder.lstm_bidirectional),
                'transformer_num_layers': getattr(config.mhc_embedder, 'transformer_num_layers', config.peptide_embedder.transformer_num_layers),
                'transformer_num_heads': getattr(config.mhc_embedder, 'transformer_num_heads', config.peptide_embedder.transformer_num_heads),
                'transformer_ff_dim': getattr(config.mhc_embedder, 'transformer_ff_dim', config.peptide_embedder.transformer_ff_dim),
                'pool': pool_in_embedder,
            }

            self.peptide_embedder = get_embedder(
                config.peptide_embedder.type,
                self.peptide_encoder.output_dim,
                peptide_embedder_config
            )

            if self.mhc_is_pooled:
                # Already pooled: a linear projection to the expected dim is enough.
                self.mhc_embedder = nn.Linear(
                    self.mhc_encoder.output_dim,
                    config.mhc_embedder.hidden_dims[-1]
                )
                mhc_pooled_dim = config.mhc_embedder.hidden_dims[-1]
            else:
                self.mhc_embedder = get_embedder(
                    config.mhc_embedder.type,
                    self.mhc_encoder.output_dim,
                    mhc_embedder_config
                )
                mhc_pooled_dim = self.mhc_embedder.output_dim

            if getattr(config, 'use_feature_norm', True):
                self.peptide_feature_norm = nn.LayerNorm(self.peptide_embedder.output_dim)
            else:
                self.peptide_feature_norm = None

            if getattr(config, 'use_feature_norm', True):
                self.mhc_feature_norm = nn.LayerNorm(mhc_pooled_dim)
            else:
                self.mhc_feature_norm = None

            if self.use_cross_attention:
                cross_attn_config = getattr(config, 'cross_attention', None)
                if cross_attn_config is None:
                    num_heads = 4
                    dropout = 0.1
                    bidirectional = True
                    pool_method = 'mean'
                else:
                    num_heads = getattr(cross_attn_config, 'num_heads', 4)
                    dropout = getattr(cross_attn_config, 'dropout', 0.1)
                    # A pooled MHC has nothing to attend over, so stay unidirectional.
                    bidirectional = False if self.mhc_is_pooled else getattr(cross_attn_config, 'bidirectional', True)
                    pool_method = getattr(cross_attn_config, 'pool_method', 'mean')

                self.cross_attention = CrossAttention(
                    peptide_dim=self.peptide_embedder.output_dim,
                    mhc_dim=mhc_pooled_dim if self.mhc_is_pooled else self.mhc_embedder.output_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    bidirectional=bidirectional
                )

                self.pep_pooling = SequencePooling(
                    input_dim=self.cross_attention.working_dim,
                    method=pool_method
                )

                if not self.mhc_is_pooled:
                    self.mhc_pooling = SequencePooling(
                        input_dim=self.cross_attention.working_dim,
                        method=pool_method
                    )
                else:
                    self.mhc_pooling = None

                pep_pooled_dim = self.cross_attention.working_dim
                mhc_pooled_dim = self.cross_attention.working_dim
            else:
                self.cross_attention = None
                self.pep_pooling = None
                self.mhc_pooling = None
                pep_pooled_dim = self.peptide_embedder.output_dim
                # mhc_pooled_dim is already set above.

            interaction_config = {
                'hidden_dims': config.interaction.hidden_dims,
                'dropout': config.interaction.dropout,
                'use_batch_norm': config.use_batch_norm,
                'attention_heads': config.interaction.attention_heads,
                'attention_dropout': config.interaction.attention_dropout,
            }

            self.interaction = get_interaction_module(
                config.interaction.type,
                pep_pooled_dim,
                mhc_pooled_dim,
                interaction_config
            )

            self.head = ClassificationHead(
                input_dim=self.interaction.output_dim,
                hidden_dims=config.head_hidden_dims,
                dropout=config.head_dropout,
                use_batch_norm=config.use_batch_norm
            )

    def forward(
        self,
        pep_encoded: torch.Tensor = None,
        pep_mask: torch.Tensor = None,
        mhc_encoded: torch.Tensor = None,
        mhc_mask: torch.Tensor = None,
        labels: torch.Tensor = None,
        apply_mixup: bool = False,
        mixup_alpha: float = 0.2,
        peptides: list = None,
        alleles: list = None,

    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass over pre-encoded tensors, or over raw peptide/allele strings.

        Returns logits, or (logits, labels_mixed) when `labels` is given.
        """
        # String inputs are encoded here so the encoders join the DDP autograd graph.
        if peptides is not None:
            device = next(self.parameters()).device
            if self.use_conditioned_architecture:
                pep_encoded, pep_mask = self.peptide_encoder(peptides, alleles)
                pep_encoded = pep_encoded.to(device)
                pep_mask    = pep_mask.to(device)
            else:
                pep_encoded, pep_mask = self.peptide_encoder(peptides)
                mhc_encoded, mhc_mask = self.mhc_encoder(alleles)
                pep_encoded = pep_encoded.to(device)
                pep_mask    = pep_mask.to(device)
                mhc_encoded = mhc_encoded.to(device)
                mhc_mask    = mhc_mask.to(device)

        pep_seq = self.peptide_embedder(pep_encoded, pep_mask)

        if self.use_conditioned_architecture:
            # Conditioning happens inside the encoder, so pep_seq is already pooled.
            if hasattr(self, 'feature_norm') and self.feature_norm is not None:
                pep_seq = self.feature_norm(pep_seq)
            return self.head(pep_seq)
        else:
            if self.mhc_is_pooled:
                mhc_rep_pre = self.mhc_embedder(mhc_encoded)  # (B, D)
                if hasattr(self, 'mhc_feature_norm') and self.mhc_feature_norm is not None:
                    mhc_rep_pre = self.mhc_feature_norm(mhc_rep_pre)
            else:
                mhc_seq = self.mhc_embedder(mhc_encoded, mhc_mask)   # (B, L, D)
                if hasattr(self, 'mhc_feature_norm') and self.mhc_feature_norm is not None:
                    mhc_seq = self.mhc_feature_norm(mhc_seq)

            if hasattr(self, 'feature_norm') and self.feature_norm is not None:
                pep_seq = self.feature_norm(pep_seq)

            if self.use_cross_attention:
                if self.mhc_is_pooled:
                    # A pooled MHC enters attention as a length-1 sequence.
                    mhc_for_attn = mhc_rep_pre.unsqueeze(1)  # (B, 1, D)
                    mhc_mask_attn = torch.ones(mhc_rep_pre.size(0), 1, dtype=torch.bool, device=mhc_rep_pre.device)

                    pep_seq, _ = self.cross_attention(pep_seq, mhc_for_attn, pep_mask, mhc_mask_attn)

                    pep_rep = self.pep_pooling(pep_seq, pep_mask)
                    mhc_rep = mhc_rep_pre  # already (B, D)
                else:
                    pep_seq, mhc_seq = self.cross_attention(pep_seq, mhc_seq, pep_mask, mhc_mask)

                    pep_rep = self.pep_pooling(pep_seq, pep_mask)
                    mhc_rep = self.mhc_pooling(mhc_seq, mhc_mask)
            else:
                # Without cross-attention the embedders have already pooled.
                if self.mhc_is_pooled:
                    pep_rep = pep_seq
                    mhc_rep = mhc_rep_pre
                else:
                    pep_rep = pep_seq
                    mhc_rep = mhc_seq

            # Mixup is applied to the pooled representations.
            labels_mixed = labels
            if apply_mixup and self.training and labels is not None and pep_rep.size(0) > 1:
                indices = torch.randperm(pep_rep.size(0), device=pep_rep.device)
                lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().to(pep_rep.device)

                pep_rep = lam * pep_rep + (1 - lam) * pep_rep[indices]
                mhc_rep = lam * mhc_rep + (1 - lam) * mhc_rep[indices]
                labels_mixed = lam * labels + (1 - lam) * labels[indices]

            combined = self.interaction(pep_rep, mhc_rep)
            logits = self.head(combined)

            if labels is not None:
                return logits, labels_mixed
            return logits

    def predict_proba(
        self,
        pep_encoded: torch.Tensor,
        pep_mask: torch.Tensor,
        mhc_encoded: torch.Tensor,
        mhc_mask: torch.Tensor
    ) -> torch.Tensor:
        """Predict probabilities."""
        logits = self(pep_encoded, pep_mask, mhc_encoded, mhc_mask, apply_mixup=False, labels=None)
        probs = torch.sigmoid(logits).squeeze(-1)
        return probs


class MultiTaskModel(nn.Module):
    """Shared encoder for multi-task checkpoints. The release uses single-task models."""

    def __init__(self, config, tasks: List[str] = ["BA", "EL_SA", "IMM"]):
        super().__init__()
        self.config = config
        self.tasks = tasks
        self.use_cross_attention = getattr(config, 'use_cross_attention', False)

        self.peptide_encoder = PeptideEncoder(
            encoding_type=config.peptide_encoder.type,
            embedding_dim=config.peptide_encoder.embedding_dim,
            esm2_model=config.peptide_encoder.esm2_model,
            esm2_cache_dir=config.peptide_encoder.esm2_cache_dir,
            esm2_frozen=config.peptide_encoder.esm2_frozen,
            iplm_ckpt=getattr(config.peptide_encoder, 'iplm_ckpt', None),
            iplm_cfg=getattr(config.peptide_encoder, 'iplm_cfg', None),
            iplm_device=getattr(config.peptide_encoder, 'iplm_device', 'cuda'),
            iplm_freeze_strategy=getattr(config.peptide_encoder, 'iplm_freeze_strategy', 'all'),
            iplm_random_init=getattr(config.peptide_encoder, 'iplm_random_init', False),
        )

        self.mhc_encoder = MHCEncoder(
            encoder_type=config.mhc_encoder.type,
            sequence_file=config.mhc_encoder.sequence_file,
            encoding_type=config.mhc_encoder.encoding_type,
            embedding_dim=config.mhc_encoder.embedding_dim,
            vocab_size=config.mhc_encoder.vocab_size,
            esm2_model=config.mhc_encoder.esm2_model,
            esm2_cache_dir=config.mhc_encoder.esm2_cache_dir,
            esm2_frozen=config.mhc_encoder.esm2_frozen,
            hvae_latent_file=getattr(config.mhc_encoder, 'hvae_latent_file', None),
        )

        self.mhc_is_pooled = config.mhc_encoder.type == "hvae"

        pool_in_embedder = not self.use_cross_attention

        peptide_embedder_config = {
            'hidden_dims': config.peptide_embedder.hidden_dims,
            'dropout': config.peptide_embedder.dropout,
            'use_batch_norm': config.use_batch_norm,
            'cnn_kernel_sizes': config.peptide_embedder.cnn_kernel_sizes,
            'cnn_num_filters': config.peptide_embedder.cnn_num_filters,
            'lstm_hidden_dim': config.peptide_embedder.lstm_hidden_dim,
            'lstm_num_layers': config.peptide_embedder.lstm_num_layers,
            'lstm_bidirectional': config.peptide_embedder.lstm_bidirectional,
            'transformer_num_layers': config.peptide_embedder.transformer_num_layers,
            'transformer_num_heads': config.peptide_embedder.transformer_num_heads,
            'transformer_ff_dim': config.peptide_embedder.transformer_ff_dim,
            'pool': pool_in_embedder,
        }

        mhc_embedder_config = {
            'hidden_dims': config.mhc_embedder.hidden_dims,
            'dropout': config.mhc_embedder.dropout,
            'use_batch_norm': config.use_batch_norm,
            'cnn_kernel_sizes': getattr(config.mhc_embedder, 'cnn_kernel_sizes', config.peptide_embedder.cnn_kernel_sizes),
            'cnn_num_filters': getattr(config.mhc_embedder, 'cnn_num_filters', config.peptide_embedder.cnn_num_filters),
            'lstm_hidden_dim': getattr(config.mhc_embedder, 'lstm_hidden_dim', config.peptide_embedder.lstm_hidden_dim),
            'lstm_num_layers': getattr(config.mhc_embedder, 'lstm_num_layers', config.peptide_embedder.lstm_num_layers),
            'lstm_bidirectional': getattr(config.mhc_embedder, 'lstm_bidirectional', config.peptide_embedder.lstm_bidirectional),
            'transformer_num_layers': getattr(config.mhc_embedder, 'transformer_num_layers', config.peptide_embedder.transformer_num_layers),
            'transformer_num_heads': getattr(config.mhc_embedder, 'transformer_num_heads', config.peptide_embedder.transformer_num_heads),
            'transformer_ff_dim': getattr(config.mhc_embedder, 'transformer_ff_dim', config.peptide_embedder.transformer_ff_dim),
            'pool': pool_in_embedder,
        }

        self.peptide_embedder = get_embedder(
            config.peptide_embedder.type,
            self.peptide_encoder.output_dim,
            peptide_embedder_config
        )

        if self.mhc_is_pooled:
            self.mhc_embedder = nn.Linear(
                self.mhc_encoder.output_dim,
                config.mhc_embedder.hidden_dims[-1]
            )
            mhc_pooled_dim = config.mhc_embedder.hidden_dims[-1]
        else:
            self.mhc_embedder = get_embedder(
                config.mhc_embedder.type,
                self.mhc_encoder.output_dim,
                mhc_embedder_config
            )
            mhc_pooled_dim = self.mhc_embedder.output_dim

        if self.use_cross_attention:
            cross_attn_config = getattr(config, 'cross_attention', None)
            if cross_attn_config is None:
                num_heads = 4
                dropout = 0.1
                bidirectional = True
                pool_method = 'mean'
            else:
                num_heads = getattr(cross_attn_config, 'num_heads', 4)
                dropout = getattr(cross_attn_config, 'dropout', 0.1)
                bidirectional = False if self.mhc_is_pooled else getattr(cross_attn_config, 'bidirectional', True)
                pool_method = getattr(cross_attn_config, 'pool_method', 'mean')

            self.cross_attention = CrossAttention(
                peptide_dim=self.peptide_embedder.output_dim,
                mhc_dim=mhc_pooled_dim if self.mhc_is_pooled else self.mhc_embedder.output_dim,
                num_heads=num_heads,
                dropout=dropout,
                bidirectional=bidirectional
            )

            self.pep_pooling = SequencePooling(
                input_dim=self.cross_attention.working_dim,
                method=pool_method
            )

            if not self.mhc_is_pooled:
                self.mhc_pooling = SequencePooling(
                    input_dim=self.cross_attention.working_dim,
                    method=pool_method
                )
            else:
                self.mhc_pooling = None

            pep_pooled_dim = self.cross_attention.working_dim
            mhc_pooled_dim = self.cross_attention.working_dim
        else:
            self.cross_attention = None
            self.pep_pooling = None
            self.mhc_pooling = None
            pep_pooled_dim = self.peptide_embedder.output_dim

        interaction_config = {
            'hidden_dims': config.interaction.hidden_dims,
            'dropout': config.interaction.dropout,
            'use_batch_norm': config.use_batch_norm,
            'attention_heads': config.interaction.attention_heads,
            'attention_dropout': config.interaction.attention_dropout,
        }

        self.interaction = get_interaction_module(
            config.interaction.type,
            pep_pooled_dim,
            mhc_pooled_dim,
            interaction_config
        )

        self.heads = MultiTaskHead(
            input_dim=self.interaction.output_dim,
            tasks=tasks,
            hidden_dims=config.head_hidden_dims,
            dropout=config.head_dropout,
            use_batch_norm=config.use_batch_norm
        )

    def forward(
        self,
        pep_encoded: torch.Tensor,
        pep_mask: torch.Tensor,
        mhc_encoded: torch.Tensor,
        mhc_mask: torch.Tensor,
        task: Optional[str] = None
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for one task, or for every task when `task` is None."""
        pep_seq = self.peptide_embedder(pep_encoded, pep_mask)

        if self.mhc_is_pooled:
            mhc_rep_pre = self.mhc_embedder(mhc_encoded)
        else:
            mhc_seq = self.mhc_embedder(mhc_encoded, mhc_mask)

        if self.use_cross_attention:
            if self.mhc_is_pooled:
                mhc_for_attn = mhc_rep_pre.unsqueeze(1)
                mhc_mask_attn = torch.ones(mhc_rep_pre.size(0), 1, dtype=torch.bool, device=mhc_rep_pre.device)
                pep_seq, _ = self.cross_attention(pep_seq, mhc_for_attn, pep_mask, mhc_mask_attn)
                pep_rep = self.pep_pooling(pep_seq, pep_mask)
                mhc_rep = mhc_rep_pre
            else:
                pep_seq, mhc_seq = self.cross_attention(pep_seq, mhc_seq, pep_mask, mhc_mask)
                pep_rep = self.pep_pooling(pep_seq, pep_mask)
                mhc_rep = self.mhc_pooling(mhc_seq, mhc_mask)
        else:
            if self.mhc_is_pooled:
                pep_rep = pep_seq
                mhc_rep = mhc_rep_pre
            else:
                pep_rep = pep_seq
                mhc_rep = mhc_seq

        combined = self.interaction(pep_rep, mhc_rep)

        if task is not None:
            return self.heads(combined, task)
        else:
            return self.heads.forward_all(combined)

    def predict_proba(
        self,
        pep_encoded: torch.Tensor,
        pep_mask: torch.Tensor,
        mhc_encoded: torch.Tensor,
        mhc_mask: torch.Tensor,
        task: str
    ) -> torch.Tensor:
        """Predict probabilities for specific task."""
        logits = self(pep_encoded, pep_mask, mhc_encoded, mhc_mask, task=task)
        probs = torch.sigmoid(logits).squeeze(-1)
        return probs
