"""
Model configuration and backbone path resolution for iPepFound checkpoints.
"""
import yaml
import os
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Union
from pathlib import Path


# Peptide-LM backbone path resolution, highest priority first:
#   IPEPFOUND_IPLM_CKPT / IPEPFOUND_IPLM_CFG    explicit override of one file
#   ${IPEPFOUND_WEIGHTS} placeholder            expanded, falling back to <repo>/weights
#   the configured path, if it exists           an existing path is never replaced
#   <weights dir>/ipepfound_backbone.{pt,yaml}  the published weights bundle
# A config rebuilt from a checkpoint carries the absolute path of the machine that trained it;
# when that path does not exist locally it falls back to the published bundle.
_WEIGHTS_ENV = "IPEPFOUND_WEIGHTS"
_IPLM_ENV = {"ckpt": "IPEPFOUND_IPLM_CKPT", "cfg": "IPEPFOUND_IPLM_CFG"}
_BACKBONE = {"ckpt": "ipepfound_backbone.pt", "cfg": "ipepfound_backbone.yaml"}

_weights_logger = logging.getLogger(__name__)


def weights_dir() -> str:
    """The published weights bundle: $IPEPFOUND_WEIGHTS if set, else <repo>/weights."""
    return os.environ.get(_WEIGHTS_ENV) or str(Path(__file__).resolve().parents[2] / "weights")


def resolve_weights_path(value: Optional[str], kind: str = "ckpt") -> Optional[str]:
    """Resolve a peptide-LM backbone path; `kind` is "ckpt" for the weights or "cfg" for its YAML."""
    if not value:
        return value
    if kind not in _BACKBONE:
        raise ValueError(f"kind must be one of {sorted(_BACKBONE)}, not {kind!r}")

    override = os.environ.get(_IPLM_ENV[kind])
    if override:
        if override != value:
            _weights_logger.info("%s overrides the configured backbone: %s -> %s",
                                 _IPLM_ENV[kind], value, override)
        return override

    if "$" in value:
        if not os.environ.get(_WEIGHTS_ENV):
            fallback = weights_dir()
            value = value.replace("${" + _WEIGHTS_ENV + "}", fallback)
            value = value.replace("$" + _WEIGHTS_ENV, fallback)
        return os.path.expandvars(value)

    if os.path.exists(value):
        return value

    resolved = os.path.join(weights_dir(), _BACKBONE[kind])
    _weights_logger.info(
        "the configured backbone %s does not exist on this machine (the checkpoint was "
        "trained elsewhere); using the weights bundle instead: %s", value, resolved)
    return resolved


@dataclass
class PeptideEncoderConfig:
    """Released checkpoints use the iplm or iplm_imm encoder."""
    type: str = "onehot"
    embedding_dim: Optional[int] = 128

    # Optional ESM-2 encoding requires fair-esm.
    esm2_model: str = "esm2_t6_8M"
    esm2_cache_dir: Optional[str] = None
    esm2_frozen: bool = True

    # iPLM specific (SSL pretrained)
    iplm_ckpt: Optional[str] = None
    iplm_cfg: Optional[str] = None
    iplm_device: str = "cuda"
    iplm_freeze_strategy: str = "none"  # "all", "none", or integer for last N layers
    # Build the iPLM architecture with random weights instead of loading the pretrained checkpoint.
    iplm_random_init: bool = False

    # Compatibility fields for unsupported conditioned encoders.
    iplm_conditioning_layer: int = 6
    iplm_mhc_encoding: str = "atchley"
    iplm_mhc_hidden_dim: int = 64
    iplm_mhc_output_dim: int = 64
    iplm_mhc_sequence_file: Optional[str] = None  # Resolve from the inference bundle.
    iplm_cross_attn_heads: int = 8
    iplm_freeze_early_layers: bool = True
    iplm_freeze_late_layers: bool = False

    # LoRA settings are retained for checkpoint loading only.
    iplm_lora_rank: int = 8
    iplm_lora_alpha: float = 8.0
    iplm_lora_dropout: float = 0.1

    iplm_mhc_use_norm: bool = True
    iplm_feature_layer: Optional[int] = None
    iplm_mask_aug_prob: float = 0.15

    use_position_interpolation: bool = False
    iplm_position_interp_target_len: int = 15
    iplm_freeze_epochs: int = 0

    # Retained for checkpoint loading.
    iplm_mhc_slot_embedding: bool = True


@dataclass
class MHCEncoderConfig:
    """Released MHC encoders use Atchley factors for pseudo-sequences."""
    type: str = "pseudo_sequence"
    sequence_file: Optional[str] = None  # Resolve from the inference bundle.
    encoding_type: str = "onehot"
    embedding_dim: int = 128

    # For learned embeddings
    vocab_size: int = 1000

    # Optional ESM-2 encoding requires fair-esm.
    esm2_model: str = "esm2_t6_8M"
    esm2_cache_dir: Optional[str] = None
    esm2_frozen: bool = True

    # Retained for checkpoint loading. The HVAE encoder is unsupported.
    hvae_latent_file: Optional[str] = None

    use_norm: bool = True


@dataclass
class EmbedderConfig:
    """Configuration for sequence embedder."""
    type: str = "mlp"  # mlp, cnn, lstm, transformer
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    dropout: float = 0.3

    # CNN specific
    cnn_kernel_sizes: List[int] = field(default_factory=lambda: [3, 5, 7])
    cnn_num_filters: int = 128

    # LSTM specific
    lstm_hidden_dim: int = 128
    lstm_num_layers: int = 2
    lstm_bidirectional: bool = True

    # Transformer specific
    transformer_num_layers: int = 3
    transformer_num_heads: int = 4
    transformer_ff_dim: int = 512

    # mean / cls
    pool_type: str = "mean"


@dataclass
class InteractionConfig:
    """Configuration for peptide-MHC interaction module."""
    type: str = "concat"  # concat, cross_attention, bilinear
    hidden_dims: List[int] = field(default_factory=lambda: [256])
    dropout: float = 0.3

    # Cross-attention specific
    attention_heads: int = 4
    attention_dropout: float = 0.1


@dataclass
class CrossAttentionConfig:
    """Configuration for residue-level cross-attention between peptide and MHC."""
    num_heads: int = 4
    dropout: float = 0.1
    bidirectional: bool = True
    pool_method: str = "mean"  # mean, max, attention, cls


@dataclass
class ModelConfig:
    """Overall model configuration."""
    name: str = "baseline_mlp"
    peptide_encoder: PeptideEncoderConfig = field(default_factory=PeptideEncoderConfig)
    mhc_encoder: MHCEncoderConfig = field(default_factory=MHCEncoderConfig)
    peptide_embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    mhc_embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    interaction: InteractionConfig = field(default_factory=InteractionConfig)

    # Cross-attention (residue-level pep-mhc attention)
    use_cross_attention: bool = False
    cross_attention: Optional[CrossAttentionConfig] = None

    # Task-specific heads
    use_batch_norm: bool = True
    head_hidden_dims: List[int] = field(default_factory=lambda: [128, 64])
    head_dropout: float = 0.3

    use_feature_norm: bool = True  # LayerNorm before the head
    use_boundary_embedding: bool = False  # For cleavage prediction tasks
    boundary_left_idx: int = 5
    boundary_right_idx: int = 6

    # Immunogenicity model (frozen iPLM + MHC-conditioned attention pool)
    imm_attn_dim: int = 128          # d_k = d_v for MHCAttnPool
    imm_anchor_k: int = 4            # front/back-k residues for the anchor pool
    imm_use_anchor: bool = False     # anchor-slice pool
    imm_use_chem: bool = False       # ProtParam globals
    imm_use_selfforeign: bool = False  # iPLM self/foreign scalar

    imm_use_prototype: bool = False
    imm_proto_k: int = 256
    imm_proto_dim: int = 128
    imm_proto_bank: str = ""
    imm_proto_tau_init: float = 1.0
    imm_use_cleavage: bool = False
    imm_cleavage_scores: str = ""
    imm_cleavage_dim: int = 1
    imm_use_flank: bool = False
    imm_flank_scores: str = ""
    imm_flank_dim: int = 50

    # Retained for checkpoint loading. The iplm_pair model is unsupported.
    pair_stage: str = "immunogenicity"
    pair_d_tok: int = 128
    pair_d_z: int = 32
    pair_d_rep: int = 128
    pair_d_diff: int = 64
    pair_rank: int = 32
    pair_n_blocks: int = 4
    pair_n_heads: int = 4
    pair_tri_hidden: int = 32
    pair_dropout: float = 0.0
    pair_recycles: int = 2
    pair_use_triangle: bool = True
    pair_update_z: bool = True
    pair_use_layer_mix: bool = True
    pair_layers: Optional[List[int]] = None
    pair_use_posmeta: bool = True
    pair_use_mutation_channel: bool = True
    pair_mhc_per_residue: bool = True
    pair_use_pocket_roles: bool = True
    pair_roles_file: Optional[str] = None
    pair_use_differential: bool = True
    pair_use_delta_pair: bool = True
    pair_use_cross_attention: bool = True
    pair_use_gate: bool = True
    pair_head_use_mhc: bool = True
    pair_use_mlm_feats: bool = False
    pair_mlm_feats: str = ""
    pair_use_assay: bool = False
    pair_assay_lut: str = ""
    pair_n_assay: int = 8
    pair_d_assay: int = 16
    pair_wt_lut: Optional[str] = None
    pair_wt_source: str = "all"
    pair_freeze_trunk: bool = False
    pair_unfreeze_top: int = 0


@dataclass
class DataConfig:
    """Training metadata retained to deserialize checkpoints. Unused at inference."""
    data_dir: Optional[str] = None
    batch_size: int = 512
    num_workers: int = 8
    pin_memory: bool = True

    # Task selection
    tasks: List[str] = field(default_factory=lambda: ["BA", "EL_SA", "IMM"])

    # Regression-task targets (TAP/STAB): `label_col` names the continuous target column, and
    # `log1p_target` trains on log1p of it, which evaluation inverts with expm1.
    label_col: str = "label"
    log1p_target: bool = True

    # Multi-allelic handling
    use_ma_data: bool = True
    ma_loss_type: str = "max"  # max, avg, any
    ma_margin: float = 0.1

    # Class balancing
    balance_classes: bool = False
    pos_weight: Optional[float] = None


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    # Optimization
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0

    # Learning rate schedule
    scheduler: str = "cosine"  # cosine, step, plateau
    warmup_epochs: int = 5
    max_epochs: int = 100

    # "regression" selects a scalar-output MSE/Huber path with no sigmoid.
    objective: str = "classification"  # classification | regression

    # Loss function
    loss_fn: str = "bce"  # classification: bce, focal · regression: mse, huber
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    huber_delta: float = 1.0  # only used when objective=regression, loss_fn=huber

    init_weights_skip_head: bool = False

    use_mtl: bool = False
    mtl_loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "BA": 1.0, "EL_SA": 1.0, "IMM": 1.0
    })
    mtl_weight_strategy: str = "fixed"  # fixed, uncertainty, gradnorm

    # Regularization
    label_smoothing: float = 0.0
    mixup_alpha: float = 0.0

    # Early stopping
    patience: int = 15
    min_delta: float = 1e-4

    # Checkpointing
    save_best_metric: str = "auprc"  # auprc, auroc
    save_frequency: int = 1  # Save every N epochs

    iplm_encoder_lr_factor: float = 0.1
    layer_lr_decay: float = 0.85
    encoder_lr: float = 0.00001

    warmup_ratio: float = 0.1   # fraction of total steps
    eval_per_epoch: int = 3
    save_steps: Optional[int] = None  # None = same as eval_steps

    # > 0 co-trains a CTERM cleavage auxiliary head alongside the main task; 0 disables it.
    cleavage_aux_weight: float = 0.0
    cleavage_aux_data_dir: Optional[str] = None  # Training only.

@dataclass
class ExperimentConfig:
    """Overall experiment configuration."""
    # Experiment metadata
    experiment_name: str = "baseline_mlp"
    output_dir: str = "outputs"
    seed: int = 42

    # Logging
    use_wandb: bool = True
    wandb_project: str = "mhc_binding"
    wandb_entity: Optional[str] = None
    log_frequency: int = 100  # Log every N batches

    # Hardware
    device: str = "cuda"
    multi_gpu: bool = True
    mixed_precision: bool = True

    # Sub-configs
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self):
        """Compose the output path; the directory itself is not created here."""
        self.output_dir = os.path.join(self.output_dir, self.experiment_name)

    def save(self, path: Optional[str] = None):
        """Save configuration to YAML file."""
        if path is None:
            path = os.path.join(self.output_dir, "config.yaml")

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(asdict(self), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def load(cls, path_or_dict: Union[str, Dict]) -> 'ExperimentConfig':
        """Load configuration from YAML file or dictionary."""
        if isinstance(path_or_dict, dict):
            config_dict = path_or_dict
        else:
            with open(path_or_dict, 'r') as f:
                config_dict = yaml.safe_load(f)

        if 'model' in config_dict:
            model_dict = config_dict['model']
            _pe = PeptideEncoderConfig(**model_dict.get('peptide_encoder', {}))
            _pe.iplm_ckpt = resolve_weights_path(_pe.iplm_ckpt, 'ckpt')
            _pe.iplm_cfg = resolve_weights_path(_pe.iplm_cfg, 'cfg')
            model_dict['peptide_encoder'] = _pe
            model_dict['mhc_encoder'] = MHCEncoderConfig(**model_dict.get('mhc_encoder', {}))
            model_dict['peptide_embedder'] = EmbedderConfig(**model_dict.get('peptide_embedder', {}))
            model_dict['mhc_embedder'] = EmbedderConfig(**model_dict.get('mhc_embedder', {}))
            model_dict['interaction'] = InteractionConfig(**model_dict.get('interaction', {}))

            if 'cross_attention' in model_dict and model_dict['cross_attention'] is not None:
                model_dict['cross_attention'] = CrossAttentionConfig(**model_dict['cross_attention'])

            config_dict['model'] = ModelConfig(**model_dict)

        if 'data' in config_dict:
            config_dict['data'] = DataConfig(**config_dict['data'])

        if 'training' in config_dict:
            config_dict['training'] = TrainingConfig(**config_dict['training'])

        return cls(**config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


def get_default_config(model_type: str = "mlp") -> ExperimentConfig:
    """Get default configuration for a specific model type."""
    config = ExperimentConfig()

    if model_type == "mlp":
        config.experiment_name = "baseline_mlp"
        config.model.peptide_embedder.type = "mlp"
        config.model.mhc_embedder.type = "mlp"

    elif model_type == "cnn":
        config.experiment_name = "baseline_cnn"
        config.model.peptide_embedder.type = "cnn"
        config.model.mhc_embedder.type = "cnn"

    elif model_type == "lstm":
        config.experiment_name = "baseline_lstm"
        config.model.peptide_embedder.type = "lstm"
        config.model.mhc_embedder.type = "lstm"

    elif model_type == "transformer":
        config.experiment_name = "baseline_transformer"
        config.model.peptide_embedder.type = "transformer"
        config.model.mhc_embedder.type = "transformer"

    return config
