"""Exercise analysis, state machines, and repetition tracking."""

from .curl_state_machine import CurlState, CurlStateMachine, CurlThresholds
from .curl_tracker import BicepCurlTracker, CurlTrackingResult
from .smoothing import AngleSmoothingFilter

__all__ = [
    "CurlState",
    "CurlThresholds",
    "CurlStateMachine",
    "AngleSmoothingFilter",
    "BicepCurlTracker",
    "CurlTrackingResult",
]
