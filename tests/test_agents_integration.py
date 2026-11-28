"""Integration tests: agents + shared memory + tracer working together."""
from agents.roles import FundingAdvisor, PitchCoach, ResearchAgent, ReviewCritic
from core.memory import SharedMemory
from core.tracer import Tracer


def _team(run_dir):
    memory, tracer = SharedMemory(), Tracer(out_dir=run_dir)
    return memory, tracer


def test_agent_writes_output_to_shared_memory(run_dir):
    memory, tracer = _team(run_dir)
    ResearchAgent(memory, tracer).run("fintech")
    assert len(memory) == 1
    assert memory.all_records()[0].author == "ResearchAgent"


def test_context_handoff_between_agents(run_dir):
    memory, tracer = _team(run_dir)
    ResearchAgent(memory, tracer).run("fintech")
    FundingAdvisor(memory, tracer).run("fintech")
    funding_step = tracer._steps[1]
    assert any("(ResearchAgent)" in c for c in funding_step["recalled_context"])


def test_critic_feedback_reaches_refine_step(run_dir):
    memory, tracer = _team(run_dir)
    pitch, critic = PitchCoach(memory, tracer), ReviewCritic(memory, tracer)
    pitch.draft("fintech")
    critic.run("fintech")
    refined = pitch.refine("fintech")
    refine_step = tracer._steps[-1]
    assert refine_step["action"] == "refine_pitch_outline"
    assert any("(ReviewCritic)" in c for c in refine_step["recalled_context"])
    assert "Refined pitch outline" in refined


def test_refine_restores_draft_action_label(run_dir):
    memory, tracer = _team(run_dir)
    pitch = PitchCoach(memory, tracer)
    pitch.refine("fintech")
    assert pitch.action == "draft_pitch_outline"
