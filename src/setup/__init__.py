"""Setup and calibration module for pre-exercise positioning and guidance."""

from .setup_checker import (
    SetupChecker,
    SetupCondition,
    SetupFeedback,
    SetupTargetLayout,
)

__all__ = [
    "SetupCondition",
    "SetupTargetLayout",
    "SetupFeedback",
    "SetupChecker",
]
