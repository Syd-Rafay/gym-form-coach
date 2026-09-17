"""Landmark representation decoupled from MediaPipe.

Provides internal dataclasses and standard skeletal topology connections.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# Standard 33 MediaPipe pose landmark indices and descriptive names
POSE_LANDMARK_NAMES: Dict[int, str] = {
    0: "NOSE",
    1: "LEFT_EYE_INNER",
    2: "LEFT_EYE",
    3: "LEFT_EYE_OUTER",
    4: "RIGHT_EYE_INNER",
    5: "RIGHT_EYE",
    6: "RIGHT_EYE_OUTER",
    7: "LEFT_EAR",
    8: "RIGHT_EAR",
    9: "MOUTH_LEFT",
    10: "MOUTH_RIGHT",
    11: "LEFT_SHOULDER",
    12: "RIGHT_SHOULDER",
    13: "LEFT_ELBOW",
    14: "RIGHT_ELBOW",
    15: "LEFT_WRIST",
    16: "RIGHT_WRIST",
    17: "LEFT_PINKY",
    18: "RIGHT_PINKY",
    19: "LEFT_INDEX",
    20: "RIGHT_INDEX",
    21: "LEFT_THUMB",
    22: "RIGHT_THUMB",
    23: "LEFT_HIP",
    24: "RIGHT_HIP",
    25: "LEFT_KNEE",
    26: "RIGHT_KNEE",
    27: "LEFT_ANKLE",
    28: "RIGHT_ANKLE",
    29: "LEFT_HEEL",
    30: "RIGHT_HEEL",
    31: "LEFT_FOOT_INDEX",
    32: "RIGHT_FOOT_INDEX",
}

# Standard skeleton connection pairs (start_index, end_index)
POSE_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    # Head / Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left Arm
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    # Right Arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # Left Leg
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Right Leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
)


@dataclass(frozen=True)
class Landmark:
    """Represents a single detected human body landmark in normalized coordinates."""

    id: int
    name: str
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


@dataclass
class PoseResult:
    """Encapsulates the detected pose result for a single frame."""

    has_pose: bool
    landmarks: List[Landmark] = field(default_factory=list)
    world_landmarks: List[Landmark] = field(default_factory=list)
    timestamp_sec: Optional[float] = None
    frame_index: Optional[int] = None

    @property
    def has_world_landmarks(self) -> bool:
        """Check if 3D world landmarks are present."""
        return bool(self.world_landmarks)

    def get_landmark_by_id(self, landmark_id: int) -> Optional[Landmark]:
        """Retrieve landmark by its numerical ID (0-32)."""
        for lm in self.landmarks:
            if lm.id == landmark_id:
                return lm
        return None

    def get_landmark(self, landmark_id: int) -> Optional[Landmark]:
        """Alias for get_landmark_by_id."""
        return self.get_landmark_by_id(landmark_id)

    def get_landmark_by_name(self, name: str) -> Optional[Landmark]:
        """Retrieve landmark by its descriptive name (case-insensitive, e.g. 'LEFT_SHOULDER' or 'left_shoulder')."""
        target_name = name.upper()
        for lm in self.landmarks:
            if lm.name.upper() == target_name:
                return lm
        return None

    def get_world_landmark_by_id(self, landmark_id: int) -> Optional[Landmark]:
        """Retrieve 3D world landmark by its numerical ID (0-32)."""
        for lm in self.world_landmarks:
            if lm.id == landmark_id:
                return lm
        return None

    def get_world_landmark(self, landmark_id: int) -> Optional[Landmark]:
        """Alias for get_world_landmark_by_id."""
        return self.get_world_landmark_by_id(landmark_id)

    def get_world_landmark_by_name(self, name: str) -> Optional[Landmark]:
        """Retrieve 3D world landmark by its descriptive name (case-insensitive, e.g. 'LEFT_SHOULDER' or 'left_shoulder')."""
        target_name = name.upper()
        for lm in self.world_landmarks:
            if lm.name.upper() == target_name:
                return lm
        return None

