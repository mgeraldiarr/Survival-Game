"""
Paket Algoritma Pengambilan Keputusan Otonom NPC (100% Pure Python Mandiri):
1. DecisionTreeAI  (Decision Tree)
2. BehaviourTreeAI (Behaviour Tree)
3. FuzzyLogicAI    (Fuzzy Logic - Mamdani & Centroid Defuzzification)
4. MarkovSystemAI  (Markov Chain Predictor + Adaptive Markov Decision System)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .behaviour_tree import BehaviourTreeAI
    from .decision_tree import DecisionTreeAI
    from .fuzzy_logic import FuzzyLogicAI
    from .markov_system import MarkovSystemAI

__all__ = [
    "DecisionTreeAI",
    "BehaviourTreeAI",
    "FuzzyLogicAI",
    "MarkovSystemAI",
]


def __getattr__(name: str):
    if name == "DecisionTreeAI":
        from .decision_tree import DecisionTreeAI
        return DecisionTreeAI
    if name == "BehaviourTreeAI":
        from .behaviour_tree import BehaviourTreeAI
        return BehaviourTreeAI
    if name == "FuzzyLogicAI":
        from .fuzzy_logic import FuzzyLogicAI
        return FuzzyLogicAI
    if name == "MarkovSystemAI":
        from .markov_system import MarkovSystemAI
        return MarkovSystemAI
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
