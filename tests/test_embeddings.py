"""Check optional embeddings and topic thresholds without model downloads."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from topicgpt_python import (
    assignment,
    correction,
    embeddings,
    generation_1,
    generation_2,
    refinement,
)
from topicgpt_python.utils import TopicTree


class Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, convert_to_tensor=True):
        self.calls.append(texts)

        def vector(text):
            if "beta" in text or text == "target":
                return [1.0, 0.0]
            if "alpha" in text:
                return [0.8, 0.6]
            return [0.0, 1.0]

        if isinstance(texts, str):
            return torch.tensor(vector(texts))
        return torch.tensor([vector(text) for text in texts])


@pytest.fixture
def api_client():
    return SimpleNamespace(
        estimate_token_count=lambda text: len(text.split()),
        iterative_prompt=lambda *args, **kwargs: "[1] beta: assigned",
        batch_prompt=lambda prompts, *args: ["[1] beta: assigned"] * len(prompts),
        truncating=lambda text, size: " ".join(text.split()[:max(0, size)]),
    )


def test_embedding_model_name_path_and_existing_encoder(monkeypatch, tmp_path):
    loaded = []

    def load(name, device):
        loaded.append((name, device))
        return Encoder()

    embeddings._load_embedding_model.cache_clear()
    monkeypatch.setattr(embeddings, "SentenceTransformer", load)
    try:
        default = embeddings.get_embedding_model()
        assert loaded == [(embeddings.DEFAULT_EMBEDDING_MODEL, None)]
        assert embeddings.get_embedding_model() is default
        local = embeddings.get_embedding_model(tmp_path, device="cpu")
        assert loaded[-1] == (str(tmp_path), "cpu")
        assert embeddings.get_embedding_model(local) is local
        assert len(loaded) == 2
    finally:
        embeddings._load_embedding_model.cache_clear()


def test_generation_uses_encoder_only_when_pruning(api_client):
    encoder = Encoder()
    options = ["[1] alpha", "[1] beta", "[1] gamma"]
    prompt = generation_1.prompt_formatting(
        "{Topics}\n{Document}", api_client, "target", None, options,
        100, False, embedding_model=encoder,
    )
    assert "[1] beta" in prompt
    assert encoder.calls == []

    prompt = generation_1.prompt_formatting(
        "{Topics}\n{Document}", api_client, "target", None, options,
        5, False, max_top_len=2, embedding_model=encoder,
    )
    assert prompt == "[1] beta\n\ntarget"
    assert encoder.calls


@pytest.mark.parametrize("assign", [assignment.assignment, assignment.assignment_batch])
def test_assignment_does_not_encode_when_topics_fit(assign, api_client):
    encoder = Encoder()
    tree = TopicTree.from_topic_list(["[1] beta (Count: 1): test"])
    responses, docs = assign(
        api_client, tree, ["target"], "{tree}\n{Document}",
        100, 0, 1, 100, False, embedding_model=encoder,
    )
    assert responses == ["[1] beta: assigned"]
    assert docs == ["target"]
    assert encoder.calls == []


@pytest.mark.parametrize("assign", [assignment.assignment, assignment.assignment_batch])
def test_assignment_pruning_uses_custom_encoder(assign, api_client):
    encoder = Encoder()
    tree = TopicTree.from_topic_list([
        "[1] alpha (Count: 1): a particularly long description of this topic",
        "[1] beta (Count: 1): relevant",
    ])
    prompts = []

    def respond(prompt, *args, **kwargs):
        prompts.append(prompt)
        return "[1] beta: assigned"

    api_client.iterative_prompt = respond
    api_client.batch_prompt = lambda items, *args: [respond(item) for item in items]
    _, docs = assign(
        api_client, tree, ["target"], "{tree}\n{Document}",
        8, 0, 1, 100, False, embedding_model=encoder,
    )
    assert "beta" in prompts[0] and "alpha" not in prompts[0]
    assert docs == ["target"]
    assert encoder.calls


@pytest.mark.parametrize("correct", [correction.correct, correction.correct_batch])
def test_correction_uses_custom_encoder_when_context_overflows(correct, api_client):
    encoder = Encoder()
    tree = TopicTree.from_topic_list([
        "[1] alpha (Count: 1): a long description of this topic",
        "[1] beta (Count: 1): relevant",
    ])
    df = pd.DataFrame({"prompted_docs": ["target"], "responses": ["Error"]})
    result = correct(
        api_client, tree, df, "{tree} {Document} {Message}", 8, [0],
        temperature=0, top_p=1, max_tokens=100, embedding_model=encoder,
    )
    assert result.responses.tolist() == ["[1] beta: assigned"]
    assert encoder.calls


def test_refinement_similarity_threshold_and_pair_limit():
    encoder = Encoder()
    names = ["alpha", "beta", "gamma"]
    pairs, _ = refinement.topic_pairs(
        names, [], threshold=0.5, num_pair=2, embedding_model=encoder,
    )
    assert pairs == ["alpha", "beta", "alpha", "gamma"]
    pairs, _ = refinement.topic_pairs(
        names, [], threshold=0.5, num_pair=1, embedding_model=encoder,
    )
    assert pairs == ["alpha", "beta"]
    pairs, _ = refinement.topic_pairs(
        names, [], threshold=0.9, embedding_model=encoder,
    )
    assert pairs == []


def test_refinement_removes_topics_at_configured_frequency(tmp_path, monkeypatch, api_client):
    topic_file = tmp_path / "topics.md"
    topic_file.write_text("[1] beta (Count: 9): common\n[1] alpha (Count: 1): rare\n")
    generation_file = tmp_path / "generation.jsonl"
    pd.DataFrame({"responses": ["[1] alpha: rare"]}).to_json(
        generation_file, orient="records", lines=True,
    )
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("{Topics}")

    prompts = []
    api_client.iterative_prompt = lambda prompt, *args: prompts.append(prompt) or "None"
    monkeypatch.setattr(refinement, "APIClient", lambda **kwargs: api_client)
    for threshold, expected in [(0.01, {"beta", "alpha"}), (0.2, {"beta"})]:
        out_path = tmp_path / f"out-{threshold}.md"
        refinement.refine_topics(
            "openai", "test", prompt_file, generation_file, topic_file, out_path,
            tmp_path / "updated.jsonl", False, True, tmp_path / "mapping.json",
            embedding_model=Encoder(), similarity_threshold=0.9,
            min_topic_frequency=threshold,
        )
        tree = TopicTree.from_topic_list(out_path, from_file=True)
        assert set(tree.get_root_descendants_name()) == expected
    assert prompts == []


def test_level_two_parent_frequency_threshold():
    tree = TopicTree.from_topic_list([
        "[1] rare (Count: 1): uncommon",
        "[1] common (Count: 2): recurring",
        "[1] frequent (Count: 20): frequent",
    ])
    df = pd.DataFrame(index=range(100))
    nodes = tree.root.descendants
    assert [node.name for node in generation_2.filter_topics_by_count(nodes, df)] == [
        "common", "frequent",
    ]
    assert [
        node.name for node in generation_2.filter_topics_by_count(nodes, df, 0.1)
    ] == ["frequent"]
