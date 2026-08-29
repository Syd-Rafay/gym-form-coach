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
    """

    def __init__(self, alpha: float = 0.65, initial_value: Optional[float] = None) -> None:
        """Initialize the smoothing filter.

        Args:
            alpha: Smoothing weight for the latest incoming sample (default: 0.65).
            initial_value: Optional initial state value.
        """
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"Alpha must be in (0.0, 1.0], got {alpha}")

        self.alpha: float = alpha
        self._current_value: Optional[float] = initial_value

    @property
    def current_value(self) -> Optional[float]:
        """Return the most recent smoothed angle value."""
        return self._current_value

    def filter(self, value: Optional[float]) -> Optional[float]:
        """Update the filter state with a new observation and return the smoothed value.

        Args:
            value: Raw measured angle in degrees, or None if landmark was missing.

        Returns:
            Optional[float]: Smoothed angle, or current state if value is None.
        """
        if value is None:
            # When landmark tracking drops momentarily, retain current smoothed state
            return self._current_value

        if self._current_value is None:
            self._current_value = float(value)
        else:
            self._current_value = (self.alpha * float(value)) + ((1.0 - self.alpha) * self._current_value)

        return self._current_value

    def reset(self, initial_value: Optional[float] = None) -> None:
        """Reset the filter state."""
        self._current_value = initial_value
