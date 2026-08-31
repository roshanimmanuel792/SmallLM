"""Axiom: a Small Language Model implemented from first principles."""

from axiom.config import AxiomConfig, ModelConfig
from axiom.model.transformer import AxiomLM

__all__ = ["AxiomConfig", "ModelConfig", "AxiomLM"]
__version__ = "0.1.0"
