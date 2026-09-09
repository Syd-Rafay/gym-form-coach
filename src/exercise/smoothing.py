from collections import deque
from typing import Deque, Optional, Tuple


class AngleSmoothingFilter:
    """Exponential Moving Average (EMA) filter with a peak-preserving detector path.

    The UI/display path keeps the existing low-pass smoothing behaviour. The
    detector path intentionally preserves true minima by bypassing the median
    prefilter and using a more aggressive EMA coefficient when the signal is
    moving toward a downward peak.

    Formula:
        ui_filtered = median(window) if median_window > 1 else x[t]
        ui_y[t] = alpha * ui_filtered + (1 - alpha) * ui_y[t-1]

        detector_x[t] = x[t] if median_window > 1 else ui_filtered
        detector_y[t] = beta * detector_x[t] + (1 - beta) * detector_y[t-1]
        beta = max(alpha, 0.90) when the latest sample is a deeper minimum than
        the current detector estimate; otherwise beta = alpha.
    """

    def __init__(
        self,
        alpha: float = 0.65,
        initial_value: Optional[float] = None,
        max_missing_frames: int = 30,
        median_window: int = 1,
        peak_preservation_alpha: float = 0.90,
    ) -> None:
        """Initialize the smoothing filter.

        Args:
            alpha: Smoothing weight for the UI-display path (default: 0.65).
            initial_value: Optional initial state value.
            max_missing_frames: Missing frame count before clearing cached state.
            median_window: Window size for median pre-filtering (default: 1, disabled).
            peak_preservation_alpha: More aggressive EMA weight used on the detector path
                when tracking a true minimum/peak contraction (default: 0.90).
        """
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"Alpha must be in (0.0, 1.0], got {alpha}")
        if not 0.0 < peak_preservation_alpha <= 1.0:
            raise ValueError(
                f"peak_preservation_alpha must be in (0.0, 1.0], got {peak_preservation_alpha}"
            )
        if max_missing_frames < 1:
            raise ValueError(f"max_missing_frames must be >= 1, got {max_missing_frames}")
        if median_window < 1:
            raise ValueError(f"median_window must be >= 1, got {median_window}")

        self.alpha: float = alpha
        self.peak_preservation_alpha: float = peak_preservation_alpha
        self.max_missing_frames: int = max_missing_frames
        self.median_window: int = median_window
        self._current_value: Optional[float] = initial_value
        self._current_detector_value: Optional[float] = initial_value
        self._missing_count: int = 0
        self._window: Deque[float] = deque(maxlen=median_window)
        if initial_value is not None and median_window > 1:
            self._window.append(float(initial_value))

    @property
    def current_value(self) -> Optional[float]:
        """Return the most recent smoothed UI angle value."""
        return self._current_value

    @property
    def detector_value(self) -> Optional[float]:
        """Return the most recent peak-preserving detector angle value."""
        return self._current_detector_value

    @property
    def missing_count(self) -> int:
        """Return the consecutive missing frame count."""
        return self._missing_count

    def _median_filter_value(self, value: float) -> float:
        """Apply optional median pre-filtering to the UI path."""
        if self.median_window <= 1:
            return value
        self._window.append(value)
        if len(self._window) < self.median_window:
            return value
        sorted_win = sorted(self._window)
        return sorted_win[len(sorted_win) // 2]

    def _apply_ema(self, value: float, previous: Optional[float], alpha: float) -> float:
        if previous is None:
            return value
        return (alpha * value) + ((1.0 - alpha) * previous)

    def filter_pair(self, value: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
        """Return (UI-smoothed angle, peak-preserving detector angle)."""
        if value is None:
            self._missing_count += 1
            if self._missing_count >= self.max_missing_frames:
                self._current_value = None
                self._current_detector_value = None
                self._window.clear()
            return self._current_value, self._current_detector_value

        self._missing_count = 0
        raw_value = float(value)

        ui_value = self._median_filter_value(raw_value)
        detector_input = raw_value if self.median_window > 1 else ui_value

        if self._current_value is None:
            self._current_value = ui_value
        else:
            self._current_value = self._apply_ema(ui_value, self._current_value, self.alpha)

        if self._current_detector_value is None:
            self._current_detector_value = detector_input
        else:
            detector_alpha = self.alpha
            if detector_input < self._current_detector_value:
                detector_alpha = max(detector_alpha, self.peak_preservation_alpha)
            self._current_detector_value = self._apply_ema(
                detector_input,
                self._current_detector_value,
                detector_alpha,
            )

        return self._current_value, self._current_detector_value

    def filter(self, value: Optional[float]) -> Optional[float]:
        """Update the filter state with a new observation and return the smoothed UI value."""
        smoothed_value, _ = self.filter_pair(value)
        return smoothed_value

    def reset(self, initial_value: Optional[float] = None) -> None:
        """Reset the filter state."""
        self._current_value = initial_value
        self._current_detector_value = initial_value
        self._missing_count = 0
        self._window.clear()
        if initial_value is not None and self.median_window > 1:
            self._window.append(float(initial_value))
