"""
probing experiments for analyzing emergent properties in trained models.

this module provides infrastructure for extracting features from model checkpoints
and analyzing correlations with molecular properties (e.g., toxicity, solubility).
"""

from directmultistep.probing.config import ProbingConfig

__all__ = ["ProbingConfig"]
