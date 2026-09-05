from collections import deque
from typing import Deque, Optional


class AngleSmoothingFilter:
    """Exponential Moving Average (EMA) filter with optional median pre-filtering.

    Formula:
        x_filtered = median(window) if median_window > 1 else x[t]
        y[t] = alpha * x_filtered + (1 - alpha) * y[t-1]

    Attributes:
        alpha: Smoothing coefficient in (0.0, 1.0].
               Higher values give faster response to quick movements;
               Lower values provide heavier smoothing and noise reduction.
        max_missing_frames: Number of consecutive None frames before resetting filter state.
        median_window: Window size for median pre-filtering (>= 1). A size of 3 filters
                       isolated 1-frame spikes while introducing minimal phase lag.
    """

    def __init__(
        self,
        alpha: float = 0.65,
        initial_value: Optional[float] = None,
        max_missing_frames: int = 30,
        median_window: int = 1,
    ) -> None:
        """Initialize the smoothing filter.

        Args:
            alpha: Smoothing weight for the latest incoming sample (default: 0.65).
            initial_value: Optional initial state value.
            max_missing_frames: Missing frame count before clearing cached state (default: 30).
            median_window: Window size for median pre-filtering (default: 1, disabled).
        """
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"Alpha must be in (0.0, 1.0], got {alpha}")
        if max_missing_frames < 1:
            raise ValueError(f"max_missing_frames must be >= 1, got {max_missing_frames}")
        if median_window < 1:
            raise ValueError(f"median_window must be >= 1, got {median_window}")

        self.alpha: float = alpha
        self.max_missing_frames: int = max_missing_frames
        self.median_window: int = median_window
        self._current_value: Optional[float] = initial_value
        self._missing_count: int = 0
        self._window: Deque[float] = deque(maxlen=median_window)
        if initial_value is not None and median_window > 1:
            self._window.append(float(initial_value))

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
                self._window.clear()
            return self._current_value

        self._missing_count = 0
        f_val = float(value)

        # Median pre-filtering to eliminate isolated landmark glitches
        if self.median_window > 1:
            self._window.append(f_val)
            if len(self._window) >= self.median_window:
                sorted_win = sorted(self._window)
                f_val = sorted_win[len(sorted_win) // 2]

        if self._current_value is None:
            self._current_value = f_val
        else:
            self._current_value = (self.alpha * f_val) + ((1.0 - self.alpha) * self._current_value)

        return self._current_value

    def reset(self, initial_value: Optional[float] = None) -> None:
        """Reset the filter state."""
        self._current_value = initial_value
        self._missing_count = 0
        self._window.clear()
        if initial_value is not None and self.median_window > 1:
            self._window.append(float(initial_value))
