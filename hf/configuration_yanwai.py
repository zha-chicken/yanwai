"""HuggingFace PretrainedConfig for 言外 (Yanwai) multi-task Chinese pragmatics model."""

from transformers import BertConfig


class YanwaiConfig(BertConfig):
    """Configuration class for `YanwaiForPragmatics` (compatible with AutoConfig / AutoModel)."""

    model_type = "yanwai"

    def __init__(
        self,
        head_dim: int = 384,
        head_dropout: float = 0.0,
        feature_version: int = 9,
        max_length: int = 224,
        cldr_emoji: bool = True,
        labels=None,
        calibration=None,
        thresholds=None,
        default_profiles=None,
        default_hostility_profiles=None,
        default_surface_profiles=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.head_dim = int(head_dim)
        self.head_dropout = float(head_dropout)
        self.feature_version = int(feature_version)
        self.max_length = int(max_length)
        self.cldr_emoji = bool(cldr_emoji)
        self.labels = list(
            labels or ("neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise")
        )
        self.calibration = calibration or {}
        self.thresholds = thresholds or {}
        self.default_profiles = default_profiles or {}
        self.default_hostility_profiles = default_hostility_profiles or {}
        self.default_surface_profiles = default_surface_profiles or {}
