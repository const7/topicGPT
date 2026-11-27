"""Check compatible API options without contacting a language model."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from topicgpt_python import (
    assign_topics,
    correct_topics,
    generate_topic_lvl1,
    generate_topic_lvl2,
    refine_topics,
    utils,
)


@pytest.fixture
def chat_client(monkeypatch):
    calls = []
    answers = iter(["response"])

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=next(answers)))]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(utils, "OpenAI", lambda **kwargs: client)
    monkeypatch.setattr(utils, "AzureOpenAI", lambda **kwargs: client)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def set_answers(values):
        nonlocal answers
        answers = iter(values)

    return calls, set_answers


@pytest.mark.parametrize(
    "backend, token_field",
    [("openai", "max_completion_tokens"), ("azure", "max_tokens"), ("ollama", "max_tokens")],
)
@pytest.mark.parametrize(
    "options",
    [
        None,
        {
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            "reasoning_effort": "low",
            "temperature": 0.25,
        },
    ],
)
def test_chat_request_kwargs_are_forwarded(chat_client, backend, token_field, options):
    calls, _ = chat_client
    client = utils.APIClient(backend, "test-model", request_kwargs=options)
    assert client.iterative_prompt("prompt", 42, 0.5, top_p=0.8, num_try=1) == "response"
    expected = {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "prompt"},
        ],
        "temperature": 0.5,
        "top_p": 0.8,
        token_field: 42,
    }
    expected.update(options or {})
    assert calls == [expected]


def test_request_kwargs_are_not_silently_ignored_for_other_backends():
    with pytest.raises(ValueError, match="OpenAI-compatible"):
        utils.APIClient("vllm", "test-model", request_kwargs={"reasoning_effort": "low"})


def test_all_pipeline_stages_accept_request_kwargs(tmp_path, monkeypatch, chat_client):
    calls, set_answers = chat_client
    set_answers([
        "[1] alpha: first\n[1] beta: second",
        "None",
        "None",
        "[1] alpha: assigned",
        "[1] alpha: corrected",
    ])
    monkeypatch.setattr(utils.APIClient, "estimate_token_count", lambda self, text: len(text.split()))

    data = tmp_path / "input.jsonl"
    pd.DataFrame({"text": ["test document"]}).to_json(data, lines=True, orient="records")
    prompt = tmp_path / "prompt.txt"
    topics = tmp_path / "topics.md"
    generated = tmp_path / "generated.jsonl"
    options = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}

    prompt.write_text("{Topics}\n{Document}")
    generate_topic_lvl1(
        "openai", "test", data, prompt, None, generated, topics, False,
        request_kwargs=options,
    )

    prompt.write_text("{Topic}\n{Document}")
    generate_topic_lvl2(
        "openai", "test", topics, generated, prompt,
        tmp_path / "subtopics.jsonl", tmp_path / "subtopics.md", False,
        max_topic_num=1, request_kwargs=options,
    )

    prompt.write_text("{Topics}")

    class SimilarEncoder:
        def encode(self, texts, convert_to_tensor=True):
            return torch.ones((len(texts), 2))

    refine_topics(
        "openai", "test", prompt, generated, topics, tmp_path / "refined.md",
        tmp_path / "refined.jsonl", False, False, tmp_path / "mapping.json",
        embedding_model=SimilarEncoder(), request_kwargs=options,
    )

    prompt.write_text("{tree}\n{Document}")
    assigned = tmp_path / "assigned.jsonl"
    assign_topics(
        "openai", "test", data, prompt, assigned, topics, False,
        request_kwargs=options,
    )

    pd.read_json(assigned, lines=True).assign(responses="Error").to_json(
        assigned, lines=True, orient="records",
    )
    prompt.write_text("{tree}\n{Document}\n{Message}")
    corrected = tmp_path / "corrected.jsonl"
    correct_topics(
        "openai", "test", assigned, prompt, topics, corrected,
        request_kwargs=options,
    )

    assert len(calls) == 5
    assert all(call["extra_body"] == options["extra_body"] for call in calls)
    assert pd.read_json(corrected, lines=True).responses.tolist() == ["[1] alpha: corrected"]
