"""Subtract aligned power measurements for one mains feed.

All series share one strictly increasing millisecond timeline. Values are
nonnegative watts or None. No resampling, persistence or network I/O here.
The correction is noncausal: a streaming caller must buffer up to five
future samples (at most 40 s) before finalizing a transition.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Optional, Sequence

Series = Sequence[Optional[float]]


@dataclass(frozen=True)
class TransitionPolicy:
    max_intervals: int = 5
    max_span_ms: int = 40_000
    min_onset_w: float = 6
    min_step_w: float = 30
    absolute_tolerance_w: float = 10
    relative_tolerance: float = 0.06
    min_excursion_w: float = 12
    excursion_to_drift: float = 2


DEFAULT_POLICY = TransitionPolicy()


@dataclass(frozen=True)
class SubtractionResult:
    signed_w: list[Optional[float]]
    corrected_ranges: list[tuple[int, int]]  # inclusive indices of replaced samples

    @property
    def inference_w(self):
        """Keep negative excess visible in signed_w, but never send it to NILM."""
        return [None if w is None else max(0.0, w) for w in self.signed_w]


def _check_series(values, size):
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != size:
        raise ValueError("All power series must match the timeline.")
    for w in values:
        if w is not None and (type(w) not in (int, float) or w < 0 or not isfinite(w)):
            raise ValueError("Expected finite nonnegative watts or null.")


def subtract_power(timestamps_ms: Sequence[int], mains_w: Series, meters_w: Sequence[Series],
                   policy: TransitionPolicy = DEFAULT_POLICY) -> SubtractionResult:
    """Subtract available readings. Missing mains remain missing.

    Missing meter samples contribute nothing and block edge correction.
    Input series are never modified. Each meter must represent a distinct load.
    """
    if not isinstance(timestamps_ms, Sequence) or not isinstance(meters_w, Sequence):
        raise ValueError("Expected a timeline and a sequence of meter series.")
    size = len(timestamps_ms)
    for i, t in enumerate(timestamps_ms):
        if type(t) is not int or abs(t) >= 2**63 or (i and t <= timestamps_ms[i - 1]):
            raise ValueError("Expected strictly increasing timestamps in milliseconds.")
    _check_series(mains_w, size)
    signed = list(mains_w)
    complete = bytearray(w is not None for w in mains_w)
    for meter in meters_w:
        _check_series(meter, size)
        for i, w in enumerate(meter):
            if w is None:
                complete[i] = 0
            elif signed[i] is not None:
                signed[i] -= w
                if not isfinite(signed[i]):
                    raise ValueError("Power total exceeds numeric range.")

    corrections = []
    a = 0
    while a + 2 < size:
        if complete[a]:
            b = _matched_end(a, timestamps_ms, mains_w, signed, complete, policy)
            if b is not None:
                # Interpolate only inside the matched anchors. Preserve both
                # endpoints and never create more power than the original feed.
                for k in range(a + 1, b):
                    fraction = (timestamps_ms[k] - timestamps_ms[a]) / (timestamps_ms[b] - timestamps_ms[a])
                    signed[k] = min(mains_w[k], signed[a] + (signed[b] - signed[a]) * fraction)
                corrections.append((a + 1, b - 1))
                a = b
                continue
        a += 1
    return SubtractionResult(signed, corrections)


def _matched_end(a, times, mains, signed, complete, policy):
    """Match one delayed step, allowing split steps from interval averaging.

    Total variation close to net change requires near-monotone movement
    on both channels. A large return excursion in either channel suggests
    a separate appliance pulse, which should be left untouched.
    """
    main_travel = meter_travel = peak = 0.0
    for b in range(a + 1, min(len(times), a + policy.max_intervals + 1)):
        if not complete[b] or times[b] - times[a] > policy.max_span_ms:
            break
        dm = mains[b] - mains[b - 1]
        dr = signed[b] - signed[b - 1]
        if b == a + 1 and abs(dr) < policy.min_onset_w:
            break
        main_travel += abs(dm)
        meter_travel += abs(dm - dr)
        delta = mains[b] - mains[a]
        drift = signed[b] - signed[a]
        step = abs(delta)
        tolerance = max(policy.absolute_tolerance_w, step * policy.relative_tolerance)
        if (b > a + 1 and step >= policy.min_step_w and abs(drift) <= tolerance
                and main_travel <= step + tolerance
                and meter_travel <= abs(delta - drift) + tolerance
                and max(policy.min_excursion_w, policy.excursion_to_drift * abs(drift)) <= peak <= step + tolerance):
            return b
        peak = max(peak, abs(drift))
    return None
