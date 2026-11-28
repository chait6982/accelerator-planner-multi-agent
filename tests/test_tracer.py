"""Unit tests: structured logging and trace output."""
import json
from pathlib import Path

from core.tracer import Tracer


def test_tracer_creates_run_dir_and_log(run_dir):
    tracer = Tracer(out_dir=run_dir)
    tracer.log("hello")
    log = (tracer.run_dir / "run.log").read_text(encoding="utf-8")
    assert "Run started" in log and "hello" in log


def test_record_step_and_finalize_writes_trace(run_dir):
    tracer = Tracer(out_dir=run_dir)
    tracer.record_step("AgentX", "act", ["ctx"], "prompt", "output", "mock", "m1")
    tracer.finalize()
    trace = json.loads(Path(tracer.run_dir, "trace.json").read_text(encoding="utf-8"))
    assert len(trace) == 1
    step = trace[0]
    assert step["step"] == 1
    assert step["agent"] == "AgentX"
    assert step["recalled_context"] == ["ctx"]
    assert {"prompt", "output", "llm_provider", "llm_model", "timestamp_utc"} <= step.keys()
