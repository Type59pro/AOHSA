"""Adaptive Octopus Hunting Search Algorithm."""

from .arms import ARMS, ArmResult
from .arms import solve_arms as solve

__all__ = ["ARMS", "ArmResult", "solve"]
