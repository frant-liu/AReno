"""Optional dashboard integration helpers."""

from __future__ import annotations

import math
from typing import Any


def record_dashboard_state(instance: Any, **kwargs: Any) -> None:
    """Record dashboard state when the backend supports it.

    Unit-test fakes and third-party backend-like objects do not need to
    implement dashboard reporting. Keeping this optional avoids coupling the
    core trainer loops to the dashboard feature.
    """

    recorder = getattr(instance, "record_dashboard_state", None)
    if recorder is not None:
        recorder(**kwargs)


def record_training_event(instance: Any, **kwargs: Any) -> None:
    """Record a structured training event when the backend supports it.

    Mirrors ``record_dashboard_state``: silently no-ops on fakes and
    third-party objects that do not implement the interface.
    """

    recorder = getattr(instance, "record_training_event", None)
    if recorder is not None:
        recorder(**kwargs)


def check_non_finite_values(result: dict, step: int, instance: Any) -> None:
    """Check a train result dict for non-finite values and record events.

    Scans every float value in ``result``; when ``math.isfinite`` returns
    ``False`` a ``non_finite_value`` event is recorded via the instance's
    ``record_training_event`` method (if available).
    """

    if not isinstance(result, dict):
        return
    for key, value in result.items():
        if isinstance(value, float) and not math.isfinite(value):
            record_training_event(
                instance,
                event_type="non_finite_value",
                step=step,
                message=f"{key} is {value} at step {step}",
                extra={"metric": key, "value": str(value)},
            )
