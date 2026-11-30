"""
Analysis module for SWE-bench trajectory behavioral analysis.

This module provides tools for:
- Parsing trajectories from different agent formats
- Classifying actions (exploration, modification, test, etc.)
- Computing behavioral metrics
- Analyzing patterns across trajectories
"""

from .parsers.base import (
    Trajectory,
    Turn,
    ActionType,
    ActionClassifier,
)

__all__ = [
    'Trajectory',
    'Turn',
    'ActionType',
    'ActionClassifier',
]
