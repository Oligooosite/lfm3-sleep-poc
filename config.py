"""Central configuration for the LFM3-1.7B Sleep Framework PoC."""

from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"


@dataclass
class ModelConfig:
    hf_model_id: str = "LiquidAI/LFM3-1.7B"
    mlx_model_id: str = "LiquidAI/LFM3-1.7B-MLX-4bit"
    trust_remote_code: bool = True
    max_seq_len: int = 1024
    max_new_tokens: int = 96
    # LFM3 recommended general sampling
    temperature: float = 0.1
    top_k: int = 50
    repetition_penalty: float = 1.1


@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # Verified in LiquidAI TRL docs for LFM3-1.7B
    target_modules: str = "all-linear"


@dataclass
class SleepConfig:
    epochs: int = 6
    lr: float = 3e-4
    weight_decay: float = 0.01
    kl_temperature: float = 1.0
    # Balance between On-Policy Reverse KL (GKD) and LTI-weighted imitation anchor
    gkd_weight: float = 0.25
    lti_imitation_weight: float = 0.75
    grad_clip: float = 1.0
    rollout_temperature: float = 0.3
    sleep_bank_dir: Path = field(default_factory=lambda: CHECKPOINT_DIR / "sleep_bank")
    sft_dir: Path = field(default_factory=lambda: CHECKPOINT_DIR / "baseline_sft")
    dream_dir: Path = field(default_factory=lambda: CHECKPOINT_DIR / "dream_adapter")


MODEL_CFG = ModelConfig()
LORA_CFG = LoRAConfig()
SLEEP_CFG = SleepConfig()
