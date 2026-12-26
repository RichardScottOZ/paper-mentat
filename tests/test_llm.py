"""Tests for optional LLM metadata extraction clients."""

from unittest.mock import MagicMock, patch

import pytest

from paper_mentat.llm import OllamaClient, OpenAIClient, _clean_json_response, _parse_llm_metadata


def test_clean_json_response_strips_fences():
    raw = '```json\n{"title": "Test"}\n```'
    assert _clean_json_response(raw) == '{"title": "Test"}'


def test_parse_llm_metadata_handles_non_dict_and_bad_types():
    assert _parse_llm_metadata("[1, 2, 3]", "Fallback", ["A"], "10.1/x") is None
    assert _parse_llm_metadata("not json", "Fallback", ["A"], "10.1/x") is None

    parsed = _parse_llm_metadata(
        '{"title": "", "authors": null, "publication_year": "2024-05", "keywords": ["ml", "geology"]}',
        "Fallback Title",
        ["Fallback Author"],
        "10.1234/abc",
    )
    assert parsed is not None
    assert parsed.title == "Fallback Title"
    assert parsed.authors == ["Fallback Author"]
    assert parsed.doi == "10.1234/abc"
    assert parsed.publication_year == 2024
    assert parsed.keywords == ["ml", "geology"]


def test_ollama_client_extracts_metadata():
    client = OllamaClient({"ollama_base_url": "http://localhost:11434/", "ollama_model": "llama3"})
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "response": '{"title": "Enhanced", "keywords": ["geophysics"], "publication_year": 2023}'
    }
    mock_resp.raise_for_status.return_value = None

    with patch("paper_mentat.llm.requests.post", return_value=mock_resp) as mock_post:
        meta = client.extract_metadata("body", "Original", ["Alice"], "10.1/a", "abs")

    assert meta is not None
    assert meta.keywords == ["geophysics"]
    assert mock_post.call_args.args[0] == "http://localhost:11434/api/generate"


def test_openai_client_requires_key_and_reads_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        OpenAIClient({})

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    client = OpenAIClient({"openai_model": "gpt-4o-mini"})
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": '{"keywords": ["mining"], "journal": "Nature"}'}}]
    }
    mock_resp.raise_for_status.return_value = None

    with patch("paper_mentat.llm.requests.post", return_value=mock_resp):
        meta = client.extract_metadata("body", "Original", ["Alice"], "10.1/a", "abs")

    assert meta is not None
    assert meta.journal == "Nature"
    assert meta.keywords == ["mining"]
