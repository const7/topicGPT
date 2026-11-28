"""Check discovery across refinement and second-level generation."""

from types import SimpleNamespace

import pandas as pd
import torch

from topicgpt_python import generation_2, refinement
from topicgpt_python.utils import TopicTree


def test_refinement_preserves_chinese_definitions_and_label_boundaries(tmp_path, monkeypatch):
    topics = tmp_path / "topics.md"
    topics.write_text("[1] 感觉 (Count: 1): 身体的感觉\n[1] 躯体感觉 (Count: 1): 躯体体验\n")
    generated = tmp_path / "generated.jsonl"
    pd.DataFrame({"text": ["甲", "乙"], "responses": [
        "[1] 感觉: 身体的感觉", "[1] 躯体感觉: 躯体体验",
    ]}).to_json(generated, orient="records", lines=True)
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("{Topics}")
    client = SimpleNamespace(iterative_prompt=lambda *args: (
        "[1] 身体感觉: 身体的感觉，包括主观体验。 ([1] 感觉, [1] 躯体感觉)"
    ))
    encoder = SimpleNamespace(encode=lambda texts, **kwargs: torch.ones((len(texts), 2)))
    monkeypatch.setattr(refinement, "APIClient", lambda **kwargs: client)
    refined_topics = tmp_path / "refined.md"
    refined_data = tmp_path / "refined.jsonl"
    refinement.refine_topics(
        "openai", "test", prompt, generated, topics, refined_topics, refined_data,
        False, False, tmp_path / "mapping.json", embedding_model=encoder,
    )
    node, = TopicTree.from_topic_list(refined_topics, from_file=True).root.children
    assert (node.name, node.count, node.desc) == ("身体感觉", 2, "身体的感觉，包括主观体验。")
    assert pd.read_json(refined_data, lines=True).refined_responses.tolist() == [
        "[1] 身体感觉: 身体的感觉", "[1] 身体感觉: 躯体体验",
    ]
    assert refinement.replace_topic_key("[1] 视觉感觉: 感觉变化", {"感觉": "身体反应"}) == (
        "[1] 视觉感觉: 感觉变化"
    )


def test_refinement_does_not_double_count_repeated_sources():
    original = ["[1] 感觉 (Count: 4): 躯体体验", "[1] 倾斜感 (Count: 1): 自身倾斜体验"]
    tree = TopicTree.from_topic_list(original)
    client = SimpleNamespace(iterative_prompt=lambda *args: "[1] 感觉: 躯体体验 ([1] 感觉, [1] 感觉)")
    encoder = SimpleNamespace(encode=lambda texts, **kwargs: torch.ones((len(texts), 2)))
    _, refined, mapping = refinement.merge_topics(
        tree, {}, "{Topics}", client, 0, 1000, 1, False, embedding_model=encoder,
    )
    assert refined.to_topic_list() == original
    assert not mapping


def test_level_two_reads_parent_definition_and_chinese_punctuation(tmp_path, monkeypatch):
    topics = tmp_path / "topics.md"
    topics.write_text("[1] 身体反应 (Count: 2): 明确的身体体验\n")
    generated = tmp_path / "generated.jsonl"
    pd.DataFrame({"text": ["甲", "乙"], "refined_responses": [
        "[1] 身体反应 : 身体体验", "[1] 身体反应: 身体体验",
    ]}).to_json(generated, orient="records", lines=True)
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("{Topic}\n{TopicDefinition}\n{Document}")
    prompts = []

    def respond(text, *args, **kwargs):
        prompts.append(text)
        return "[1] 身体反应\n[2] 躯体感觉 (Document: 1, 2): 主观感觉，包括麻木、刺痛。"

    monkeypatch.setattr(generation_2, "APIClient", lambda **kwargs: SimpleNamespace(
        estimate_token_count=len, iterative_prompt=respond,
    ))
    tree = generation_2.generate_topic_lvl2(
        "openai", "test", topics, generated, prompt, tmp_path / "lvl2.jsonl",
        tmp_path / "hierarchy.md", False,
    )
    assert len(prompts) == 1 and "明确的身体体验" in prompts[0]
    assert "Document 1\n甲\nDocument 2\n乙" in prompts[0]
    parent, = tree.root.children
    child, = parent.children
    assert (child.name, child.desc) == ("躯体感觉", "主观感觉，包括麻木、刺痛。")
