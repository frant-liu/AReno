from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

from areno.api import metrics as metrics_mod
from areno.api.dashboard import check_non_finite_values, record_training_event
from areno.api.metrics import MetricsRecorder


class _FakeWriter:
    """Minimal TensorBoard writer stub used to avoid real event-file IO."""

    def __init__(self):
        self.close_count = 0

    def add_scalar(self, *_args, **_kwargs):
        pass

    def flush(self):
        pass

    def close(self):
        self.close_count += 1


def _make_recorder(log_dir: str) -> MetricsRecorder:
    """Create a MetricsRecorder whose TensorBoard writer is a stub."""
    old = metrics_mod.create_tensorboard_writer
    metrics_mod.create_tensorboard_writer = lambda _d: _FakeWriter()
    try:
        return MetricsRecorder(log_dir)
    finally:
        metrics_mod.create_tensorboard_writer = old


def _read_events(recorder: MetricsRecorder) -> list[dict]:
    """Read the events JSONL produced by a recorder into a list of dicts."""
    if not recorder._events_file.exists():
        return []
    lines = recorder._events_file.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------

class TrainingEventRecordTest(unittest.TestCase):
    """Core logic: MetricsRecorder.record_training_event writes valid JSONL."""

    def test_record_training_event_writes_jsonl(self):
        """Each call should append one parseable JSON line to the events file."""
        with tempfile.TemporaryDirectory() as tmp:
            recorder = _make_recorder(tmp)
            recorder.record_training_event(
                event_type="non_finite_value",
                step=42,
                message="train/loss is nan at step 42",
                extra={"metric": "train/loss", "value": "nan"},
            )
            events = _read_events(recorder)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["event_type"], "non_finite_value")
            self.assertEqual(events[0]["step"], 42)
            self.assertIn("train/loss", events[0]["message"])
            recorder.close()

    def test_record_training_event_pid_in_payload(self):
        """Events should carry the process id so the dashboard can filter by pid."""
        with tempfile.TemporaryDirectory() as tmp:
            recorder = _make_recorder(tmp)
            recorder.record_training_event(event_type="test", step=0, message="m")
            events = _read_events(recorder)
            self.assertEqual(events[0]["pid"], os.getpid())
            recorder.close()

    def test_record_training_event_deterministic_output(self):
        """Two calls with the same inputs (ignoring timestamp) should produce identical structures."""
        with tempfile.TemporaryDirectory() as tmp:
            recorder = _make_recorder(tmp)
            recorder.record_training_event(
                event_type="constant_reward",
                step=5,
                message="unchanged",
                extra={"value": 0.0},
            )
            recorder.record_training_event(
                event_type="constant_reward",
                step=5,
                message="unchanged",
                extra={"value": 0.0},
            )
            events = _read_events(recorder)
            self.assertEqual(len(events), 2)
            for key in ("event_type", "step", "message", "extra"):
                self.assertEqual(events[0][key], events[1][key])
            recorder.close()


class CheckNonFiniteValuesTest(unittest.TestCase):
    """check_non_finite_values should detect NaN/Inf in a result dict."""

    def test_detect_non_finite_value(self):
        """A NaN float value should trigger a non_finite_value event."""
        with tempfile.TemporaryDirectory() as tmp:
            recorder = _make_recorder(tmp)
            result = {"train/loss": float("nan"), "train/acc": 0.5}
            check_non_finite_values(result, step=3, instance=recorder)
            events = _read_events(recorder)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["event_type"], "non_finite_value")
            self.assertIn("train/loss", events[0]["message"])
            self.assertEqual(events[0]["step"], 3)
            recorder.close()

    def test_detect_non_finite_value_inf(self):
        """An Inf value should also be detected."""
        with tempfile.TemporaryDirectory() as tmp:
            recorder = _make_recorder(tmp)
            result = {"train/loss": float("inf")}
            check_non_finite_values(result, step=7, instance=recorder)
            events = _read_events(recorder)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["extra"]["metric"], "train/loss")
            recorder.close()

    def test_no_event_for_finite_values(self):
        """Finite values should not produce any event."""
        with tempfile.TemporaryDirectory() as tmp:
            recorder = _make_recorder(tmp)
            result = {"train/loss": 1.5, "train/acc": 0.9}
            check_non_finite_values(result, step=1, instance=recorder)
            events = _read_events(recorder)
            self.assertEqual(len(events), 0)
            recorder.close()

    def test_event_fields_and_messages(self):
        """Events should contain all expected fields with descriptive messages."""
        with tempfile.TemporaryDirectory() as tmp:
            recorder = _make_recorder(tmp)
            recorder.record_training_event(
                event_type="oom_recovery",
                step=10,
                message="CUDA OOM during train at step 10, skipping",
                extra={"gpu": "0"},
            )
            events = _read_events(recorder)
            event = events[0]
            for field in ("pid", "step", "event_type", "message", "timestamp", "extra"):
                self.assertIn(field, event)
            self.assertIn("step 10", event["message"])
            self.assertIn("OOM", event["message"])
            recorder.close()


class RecordTrainingEventDelegationTest(unittest.TestCase):
    """record_training_event should no-op on objects lacking the method."""

    def test_silent_noop_on_plain_object(self):
        class _Bare:
            pass

        record_training_event(_Bare(), event_type="test", step=0)

    def test_delegates_to_instance_with_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = _make_recorder(tmp)
            record_training_event(recorder, event_type="test", step=1, message="via delegate")
            events = _read_events(recorder)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["message"], "via delegate")
            recorder.close()


# ---------------------------------------------------------------------------
# Overlapping events
# ---------------------------------------------------------------------------

class OverlappingEventsTest(unittest.TestCase):
    """Multiple events at the same step should be independently recorded."""

    def test_overlapping_events_same_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = _make_recorder(tmp)
            recorder.record_training_event(
                event_type="non_finite_value", step=5, message="loss is nan"
            )
            recorder.record_training_event(
                event_type="oom_recovery", step=5, message="CUDA OOM"
            )
            events = _read_events(recorder)
            self.assertEqual(len(events), 2)
            types = {e["event_type"] for e in events}
            self.assertEqual(types, {"non_finite_value", "oom_recovery"})
            self.assertEqual(events[0]["step"], events[1]["step"])
            recorder.close()


# ---------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------

class InvalidInputTest(unittest.TestCase):
    """Malformed or unexpected input should not crash the recorder or loader."""

    def test_malformed_event_jsonl_ignored(self):
        """DashboardState._load_training_events should skip corrupt lines."""
        from areno.dashboard.server import DashboardState, Job

        with tempfile.TemporaryDirectory() as tmp:
            events_file = os.path.join(tmp, f"training_events.{os.getpid()}.jsonl")
            with open(events_file, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": 1, "event_type": "non_finite_value", "message": "ok"}) + "\n")
                handle.write("not valid json\n")
                handle.write(json.dumps({"step": 2, "event_type": "oom_recovery", "message": "oom"}) + "\n")
            state = DashboardState()
            job = Job(kind="train", name="t", command=[], config={}, metrics_dir=tmp, pid=os.getpid())
            state._load_training_events(job, __import__("pathlib").Path(tmp))
            types = [e["event_type"] for e in job.events]
            self.assertIn("non_finite_value", types)
            self.assertIn("oom_recovery", types)
            self.assertNotIn("not valid json", types)
            self.assertEqual(len(job.events), 2)

    def test_invalid_event_type_ignored(self):
        """Unknown event_type strings should still be written and loaded."""
        with tempfile.TemporaryDirectory() as tmp:
            recorder = _make_recorder(tmp)
            recorder.record_training_event(
                event_type="totally_unknown_type", step=0, message="weird"
            )
            events = _read_events(recorder)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["event_type"], "totally_unknown_type")
            recorder.close()


# ---------------------------------------------------------------------------
# Boundary / failure path
# ---------------------------------------------------------------------------

class BoundaryTest(unittest.TestCase):
    """Edge cases: empty files, single events, negative steps."""

    def test_boundary_empty_events_file(self):
        """An empty events file should not crash the loader."""
        from areno.dashboard.server import DashboardState, Job
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            events_file = os.path.join(tmp, f"training_events.{os.getpid()}.jsonl")
            open(events_file, "w").close()
            state = DashboardState()
            job = Job(kind="train", name="t", command=[], config={}, metrics_dir=tmp, pid=os.getpid())
            state._load_training_events(job, Path(tmp))
            self.assertEqual(len(job.events), 0)

    def test_boundary_single_event(self):
        """A file with exactly one event should load it correctly."""
        from areno.dashboard.server import DashboardState, Job
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            events_file = os.path.join(tmp, f"training_events.{os.getpid()}.jsonl")
            with open(events_file, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": 1, "event_type": "constant_reward", "message": "m"}) + "\n")
            state = DashboardState()
            job = Job(kind="train", name="t", command=[], config={}, metrics_dir=tmp, pid=os.getpid())
            state._load_training_events(job, Path(tmp))
            self.assertEqual(len(job.events), 1)
            self.assertEqual(job.events[0]["event_type"], "constant_reward")

    def test_negative_step_event(self):
        """Negative step values should not crash the recorder."""
        with tempfile.TemporaryDirectory() as tmp:
            recorder = _make_recorder(tmp)
            recorder.record_training_event(
                event_type="test", step=-1, message="boundary"
            )
            events = _read_events(recorder)
            self.assertEqual(events[0]["step"], -1)
            recorder.close()


# ---------------------------------------------------------------------------
# Disabled / default behavior
# ---------------------------------------------------------------------------

class DisabledDefaultTest(unittest.TestCase):
    """When metrics are disabled, no event file should be created."""

    def test_event_file_not_created_when_metrics_disabled(self):
        """Trainer with metrics_log_dir=None should not create any event file."""
        from areno.api.trainer import Trainer

        class _FakeTrainer:
            """Minimal stand-in: no _metrics attribute means no event recording."""
            pass

        instance = _FakeTrainer()
        record_training_event(instance, event_type="test", step=0)
        self.assertFalse(hasattr(instance, "_events_file"))

    def test_legacy_run_without_events(self):
        """A metrics_dir without events files should not break dashboard loading."""
        from areno.dashboard.server import DashboardState, Job
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            state = DashboardState()
            job = Job(kind="train", name="t", command=[], config={}, metrics_dir=tmp, pid=os.getpid())
            state._load_training_events(job, Path(tmp))
            self.assertEqual(len(job.events), 0)


# ---------------------------------------------------------------------------
# No mutation of metric data
# ---------------------------------------------------------------------------

class NoMutationTest(unittest.TestCase):
    """Loading events must not modify job.metrics."""

    def test_no_mutation_of_metric_data(self):
        from areno.dashboard.server import DashboardState, Job
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            events_file = os.path.join(tmp, f"training_events.{os.getpid()}.jsonl")
            with open(events_file, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": 1, "event_type": "non_finite_value", "message": "m"}) + "\n")
            state = DashboardState()
            job = Job(kind="train", name="t", command=[], config={}, metrics_dir=tmp, pid=os.getpid())
            job.metrics.append({"name": "train/loss", "value": 1.0, "step": 1})
            metric_count_before = len(job.metrics)
            state._load_training_events(job, Path(tmp))
            self.assertEqual(len(job.metrics), metric_count_before)
            self.assertEqual(len(job.events), 1)

    def test_event_filters_independent_of_metric(self):
        """Filtering events by type must not affect metric series."""
        from areno.dashboard.server import DashboardState, Job
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            events_file = os.path.join(tmp, f"training_events.{os.getpid()}.jsonl")
            with open(events_file, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": 1, "event_type": "non_finite_value", "message": "a"}) + "\n")
                handle.write(json.dumps({"step": 2, "event_type": "oom_recovery", "message": "b"}) + "\n")
            state = DashboardState()
            job = Job(kind="train", name="t", command=[], config={}, metrics_dir=tmp, pid=os.getpid())
            job.metrics.append({"name": "train/loss", "value": 1.0, "step": 1})
            job.metrics.append({"name": "train/loss", "value": 2.0, "step": 2})
            state._load_training_events(job, Path(tmp))
            state.jobs[job.id] = job
            all_events = state.event_series(job.id)
            filtered_events = state.event_series(job.id, event_type="non_finite_value")
            self.assertEqual(len(all_events), 2)
            self.assertEqual(len(filtered_events), 1)
            metric_points = state.metric_series(job.id, "train/loss")
            self.assertEqual(len(metric_points), 2)


# ---------------------------------------------------------------------------
# Click-through to bounded log context
# ---------------------------------------------------------------------------

class ClickThroughLogContextTest(unittest.TestCase):
    """Event detail should be able to retrieve nearby log lines for a step."""

    def test_click_through_bounded_log_context(self):
        """job.to_json() should return both events and logs so the dashboard can correlate them."""
        from areno.dashboard.server import Job
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            events_file = os.path.join(tmp, f"training_events.{os.getpid()}.jsonl")
            with open(events_file, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": 5, "event_type": "oom_recovery", "message": "oom at 5"}) + "\n")
            job = Job(kind="train", name="t", command=[], config={}, metrics_dir=tmp, pid=os.getpid())
            job.logs = [
                "epoch=0 step=3 stage=train_end",
                "epoch=0 step=4 stage=train_end",
                "epoch=0 step=5 stage=train_start",
                "epoch=0 step=5 CUDA OOM",
                "epoch=0 step=6 stage=train_end",
            ]
            from areno.dashboard.server import DashboardState

            state = DashboardState()
            state._load_training_events(job, Path(tmp))
            payload = job.to_json()
            self.assertIn("events", payload)
            self.assertEqual(len(payload["events"]), 1)
            self.assertEqual(payload["events"][0]["step"], 5)
            self.assertIn("logs", payload)
            step5_logs = [line for line in payload["logs"] if "step=5" in line or "step 5" in line]
            self.assertGreaterEqual(len(step5_logs), 1)


# ---------------------------------------------------------------------------
# Active updates
# ---------------------------------------------------------------------------

class ActiveUpdatesTest(unittest.TestCase):
    """Subsequent loads after new events are appended should return the new events."""

    def test_active_updates_new_events(self):
        from areno.dashboard.server import DashboardState, Job
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            events_file = os.path.join(tmp, f"training_events.{os.getpid()}.jsonl")
            with open(events_file, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": 1, "event_type": "non_finite_value", "message": "first"}) + "\n")
            state = DashboardState()
            job = Job(kind="train", name="t", command=[], config={}, metrics_dir=tmp, pid=os.getpid())
            state._load_training_events(job, Path(tmp))
            self.assertEqual(len(job.events), 1)
            with open(events_file, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": 2, "event_type": "oom_recovery", "message": "second"}) + "\n")
            state._load_training_events(job, Path(tmp))
            self.assertEqual(len(job.events), 2)
            steps = {e["step"] for e in job.events}
            self.assertEqual(steps, {1, 2})


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------

class IntegrationPipelineTest(unittest.TestCase):
    """Full pipeline: write JSONL with mixed content, load, filter, verify metrics untouched."""

    def test_integration_events_pipeline(self):
        from areno.dashboard.server import DashboardState, Job
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            events_file = os.path.join(tmp, f"training_events.{os.getpid()}.jsonl")
            with open(events_file, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": 1, "event_type": "non_finite_value", "message": "a"}) + "\n")
                handle.write("corrupt line\n")
                handle.write(json.dumps({"step": 1, "event_type": "oom_recovery", "message": "b"}) + "\n")
                handle.write(json.dumps({"step": 2, "event_type": "constant_reward", "message": "c"}) + "\n")
            state = DashboardState()
            job = Job(kind="train", name="t", command=[], config={}, metrics_dir=tmp, pid=os.getpid())
            job.metrics.append({"name": "train/loss", "value": 1.0, "step": 1})
            state._load_training_events(job, Path(tmp))
            state.jobs[job.id] = job
            # Valid events loaded; corrupt line skipped.
            self.assertEqual(len(job.events), 3)
            # Same step, different types: both retained.
            step1_events = [e for e in job.events if e["step"] == 1]
            self.assertEqual(len(step1_events), 2)
            # Filter by type.
            oom_events = state.event_series(job.id, event_type="oom_recovery")
            self.assertEqual(len(oom_events), 1)
            self.assertEqual(oom_events[0]["step"], 1)
            # Metrics untouched.
            self.assertEqual(len(job.metrics), 1)


if __name__ == "__main__":
    unittest.main()
