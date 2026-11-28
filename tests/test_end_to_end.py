"""End-to-end tests: full orchestrator run and the CLI demo."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.orchestrator import AcceleratorPlanner

EXPECTED_ORDER = [
    ("ResearchAgent", "market_research"),
    ("FundingAdvisor", "funding_recommendations"),
    ("PitchCoach", "draft_pitch_outline"),
    ("ReviewCritic", "critique_pitch"),
    ("PitchCoach", "refine_pitch_outline"),
]


@pytest.mark.parametrize("domain", ["fintech", "healthtech", "climatetech"])
def test_full_pipeline_produces_refined_outline_and_trace(run_dir, domain):
    planner = AcceleratorPlanner(out_dir=run_dir)
    final = planner.run(domain)

    assert "Refined pitch outline" in final
    trace = json.loads(Path(planner.tracer.run_dir, "trace.json").read_text(encoding="utf-8"))
    assert [(s["agent"], s["action"]) for s in trace] == EXPECTED_ORDER
    assert len(planner.memory) == 5


def test_cli_demo_runs(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(repo / "demo" / "run_demo.py"), "--domain", "fintech"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
        env={**{k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}, "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode == 0, result.stderr
    assert "FINAL REFINED PITCH OUTLINE" in result.stdout
