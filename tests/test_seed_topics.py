"""Seed definitions are priors, not document observations."""

from types import SimpleNamespace

import pandas as pd

from topicgpt_python import generation_1
from topicgpt_python.utils import TopicTree


def test_seed_topics_use_definitions_and_count_only_observations(tmp_path, monkeypatch):
    seeds = tmp_path / "seeds.md"
    seeds.write_text("[1] 身体反应: 明确的躯体感觉\n[1] 记忆\n[1] 听觉: 听觉体验\n")
    data = tmp_path / "data.jsonl"
    pd.DataFrame({"text": ["甲", "乙", "丙"]}).to_json(
        data, lines=True, orient="records"
    )
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("{Topics}\n{Document}")
    answers = iter([
        "[1] 身体反应: 感觉变化\n[1] 记忆: 明确的回忆",
        "[1] 视觉: 视觉内容变化",
        "[1] 身体反应: 感觉变化",
    ])
    prompts = []

    def respond(text, *args, **kwargs):
        prompts.append(text)
        return next(answers)

    monkeypatch.setattr(generation_1, "APIClient", lambda **kwargs: SimpleNamespace(
        estimate_token_count=len, iterative_prompt=respond,
    ))
    topic_file = tmp_path / "topics.md"
    generation_1.generate_topic_lvl1(
        "openai", "test", data, prompt, seeds, tmp_path / "generated.jsonl",
        topic_file, False, include_topic_definitions=True,
    )

    assert all("[1] 身体反应: 明确的躯体感觉" in text for text in prompts)
    assert "[1] 记忆: 明确的回忆" in prompts[1]
    assert "[1] 视觉: 视觉内容变化" in prompts[2]
    nodes = TopicTree.from_topic_list(topic_file, from_file=True).root.children
    assert {node.name: (node.count, node.desc) for node in nodes} == {
        "身体反应": (2, "明确的躯体感觉"),
        "记忆": (1, "明确的回忆"),
        "视觉": (1, "视觉内容变化"),
    }
