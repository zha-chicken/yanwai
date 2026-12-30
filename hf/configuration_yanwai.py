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
        use_v13_glyph: bool = True,
        use_v13_ascii: bool = True,
        use_v13_dyn_gate: bool = True,
        use_v13_sym_xattn: bool = True,
        use_v13_hint: bool = False,
        use_v14_nonneg_py: bool = True,
        use_v14_sarc_bridge: bool = True,
        use_v14_salience_pool: bool = True,
        use_v15_loop_readout: bool = True,
        use_v15_uploop: bool = False,
        v15_uploop_steps: int = 2,
        use_v16_speaker_contrast: bool = True,
        py_d_model=None,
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
        self.use_v13_glyph = bool(use_v13_glyph)
        self.use_v13_ascii = bool(use_v13_ascii)
        self.use_v13_dyn_gate = bool(use_v13_dyn_gate)
        self.use_v13_sym_xattn = bool(use_v13_sym_xattn)
        self.use_v13_hint = bool(use_v13_hint)
        self.use_v14_nonneg_py = bool(use_v14_nonneg_py)
        self.use_v14_sarc_bridge = bool(use_v14_sarc_bridge)
        self.use_v14_salience_pool = bool(use_v14_salience_pool)
        self.use_v15_loop_readout = bool(use_v15_loop_readout)
        self.use_v15_uploop = bool(use_v15_uploop)
        self.v15_uploop_steps = int(v15_uploop_steps)
        self.use_v16_speaker_contrast = bool(use_v16_speaker_contrast)
        self.py_d_model = None if py_d_model is None else int(py_d_model)
        self.labels = list(
            labels or ("neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise")
        )
        self.calibration = calibration or {}
        self.thresholds = thresholds or {}
        self.default_profiles = default_profiles or {}
        self.default_hostility_profiles = default_hostility_profiles or {}
        self.default_surface_profiles = default_surface_profiles or {}
