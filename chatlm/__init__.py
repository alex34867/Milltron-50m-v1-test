"""Milltron 50m-v1-test: a tiny English chat model written from scratch in PyTorch."""

from .config import ModelConfig
from .model import MilltronForCausalLM

__all__ = ["ModelConfig", "MilltronForCausalLM", "__version__"]
__version__ = "0.1.0"
