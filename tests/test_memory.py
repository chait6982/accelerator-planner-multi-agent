"""Unit tests: vector embedding, cosine similarity and SharedMemory recall."""
import pytest

from core.memory import SharedMemory, cosine, embed


def test_embed_counts_lowercased_tokens():
    vec = embed("Fintech fintech PAYMENTS!")
    assert vec["fintech"] == 2
    assert vec["payments"] == 1


def test_cosine_identical_vectors_is_one():
    v = embed("open banking apis")
    assert cosine(v, v) == pytest.approx(1.0)


def test_cosine_disjoint_or_empty_is_zero():
    assert cosine(embed("alpha beta"), embed("gamma delta")) == 0.0
    assert cosine(embed(""), embed("anything")) == 0.0


def test_recall_returns_most_similar_first():
    mem = SharedMemory()
    mem.add("A", "grid flexibility and carbon accounting")
    mem.add("B", "open banking and real-time payments")
    results = mem.recall("real-time payments banking", k=2)
    assert results[0].author == "B"


def test_recall_respects_k_and_drops_zero_scores():
    mem = SharedMemory()
    for i in range(5):
        mem.add(f"agent{i}", f"fintech note {i}")
    mem.add("other", "completely unrelated words")
    results = mem.recall("fintech", k=3)
    assert len(results) == 3
    assert all(r.author != "other" for r in results)


def test_recall_excludes_author():
    mem = SharedMemory()
    mem.add("PitchCoach", "pitch outline fintech")
    mem.add("ReviewCritic", "critique of pitch outline fintech")
    results = mem.recall("pitch outline", exclude_author="PitchCoach")
    assert [r.author for r in results] == ["ReviewCritic"]


def test_len_and_all_records_is_a_copy():
    mem = SharedMemory()
    mem.add("A", "one")
    records = mem.all_records()
    records.clear()
    assert len(mem) == 1
