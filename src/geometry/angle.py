"""Pure 2D mathematical geometry functions for angle calculation.

Operates purely on 2D coordinates without external library or MediaPipe coupling.
"""

import math
from typing import Optional, Sequence, Tuple, Union

Point2D = Union[Tuple[float, float], Sequence[float]]

EPSILON = 1e-7


def calculate_angle_2d(
    a: Optional[Point2D],
    b: Optional[Point2D],
    c: Optional[Point2D],
) -> Optional[float]:
    """Calculate the interior angle at vertex B formed by line segments BA and BC.

    Args:
        a: First endpoint (x, y).
        b: Joint vertex (x, y) where the angle is measured.
        c: Second endpoint (x, y).

    Returns:
        Optional[float]: Angle in degrees within [0.0, 180.0], or None if inputs
        are invalid, missing, coincident, or form zero-length vectors.
    """
    if a is None or b is None or c is None:
        return None

    try:
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        cx, cy = float(c[0]), float(c[1])
    except (IndexError, TypeError, ValueError):
        return None

    # Vectors from vertex B to endpoints A and C
    ba_x, ba_y = ax - bx, ay - by
    bc_x, bc_y = cx - bx, cy - by

    # Magnitudes (Euclidean norms)
    norm_ba = math.hypot(ba_x, ba_y)
    norm_bc = math.hypot(bc_x, bc_y)

    # Check for coincident points or zero-length vectors
    if norm_ba < EPSILON or norm_bc < EPSILON:
        return None

    # Dot product
    dot_product = (ba_x * bc_x) + (ba_y * bc_y)

    # Cosine value clamped to [-1.0, 1.0] for numerical safety
    cos_theta = dot_product / (norm_ba * norm_bc)
    cos_theta = max(-1.0, min(1.0, cos_theta))

    # Angle in degrees [0.0, 180.0]
    angle_rad = math.acos(cos_theta)
    return math.degrees(angle_rad)


def calculate_angle_with_vertical(
    origin: Optional[Point2D],
    target: Optional[Point2D],
    vertical_direction: Point2D = (0.0, -1.0),
) -> Optional[float]:
    """Calculate the angle in degrees between vector (origin -> target) and a vertical reference vector.

    In image coordinate space, y increases downwards, so an upward vertical vector
    is (0.0, -1.0).

    Args:
        origin: Start point of vector (e.g. Hip).
        target: End point of vector (e.g. Shoulder).
        vertical_direction: Reference vertical direction vector (default: (0.0, -1.0) for upwards).

    Returns:
        Optional[float]: Angle in degrees within [0.0, 180.0], or None if inputs
        are invalid, missing, coincident, or form zero-length vectors.
    """
    if origin is None or target is None or vertical_direction is None:
        return None

    try:
        ox, oy = float(origin[0]), float(origin[1])
        tx, ty = float(target[0]), float(target[1])
        vx, vy = float(vertical_direction[0]), float(vertical_direction[1])
    except (IndexError, TypeError, ValueError):
        return None

    vec_x, vec_y = tx - ox, ty - oy
    norm_vec = math.hypot(vec_x, vec_y)
    norm_vert = math.hypot(vx, vy)

    if norm_vec < EPSILON or norm_vert < EPSILON:
        return None

    dot_product = (vec_x * vx) + (vec_y * vy)
    cos_theta = dot_product / (norm_vec * norm_vert)
    cos_theta = max(-1.0, min(1.0, cos_theta))

    angle_rad = math.acos(cos_theta)
    return math.degrees(angle_rad)
