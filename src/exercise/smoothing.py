"""Temporal smoothing filters for landmark and joint angle signals.

Provides lightweight exponential moving average filtering without heavy dependencies.
"""

from typing import Optional


class AngleSmoothingFilter:
    """Exponential Moving Average (EMA) filter for 1D angle streams.

    Formula:
        y[t] = alpha * x[t] + (1 - alpha) * y[t-1]

    Attributes:
        alpha: Smoothing coefficient in (0.0, 1.0].
               Higher values give faster response to quick movements;
               Lower values provide heavier smoothing and noise reduction.
        max_missing_frames: Number of consecutive None frames before resetting filter state.
    """

    def __init__(
        self,
        alpha: float = 0.65,
        initial_value: Optional[float] = None,
        max_missing_frames: int = 30,
    ) -> None:
        """Initialize the smoothing filter.

        Args:
            alpha: Smoothing weight for the latest incoming sample (default: 0.65).
            initial_value: Optional initial state value.
            max_missing_frames: Missing frame count before clearing cached state (default: 30).
        """
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"Alpha must be in (0.0, 1.0], got {alpha}")
        if max_missing_frames < 1:
            raise ValueError(f"max_missing_frames must be >= 1, got {max_missing_frames}")

        self.alpha: float = alpha
        self.max_missing_frames: int = max_missing_frames
        self._current_value: Optional[float] = initial_value
        self._missing_count: int = 0

    @property
    def current_value(self) -> Optional[float]:
        """Return the most recent smoothed angle value."""
        return self._current_value

    @property
    def missing_count(self) -> int:
        """Return the consecutive missing frame count."""
        return self._missing_count

    def filter(self, value: Optional[float]) -> Optional[float]:
        """Update the filter state with a new observation and return the smoothed value.

        Args:
            value: Raw measured angle in degrees, or None if landmark was missing.

        Returns:
            Optional[float]: Smoothed angle, or None if tracking is lost.
        """
        if value is None:
            self._missing_count += 1
            if self._missing_count >= self.max_missing_frames:
                self._current_value = None
            return self._current_value

        self._missing_count = 0
        if self._current_value is None:
            self._current_value = float(value)
        else:
            self._current_value = (self.alpha * float(value)) + ((1.0 - self.alpha) * self._current_value)

        return self._current_value

    def reset(self, initial_value: Optional[float] = None) -> None:
        """Reset the filter state."""
        self._current_value = initial_value
        self._missing_count = 0
