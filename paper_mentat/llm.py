"""Optional LLM clients for enhanced metadata extraction."""

import json
import logging
import os
from typing import Any, Dict, List, Optional

import requests

from .models import PaperMetadata, clean_doi

logger = logging.getLogger(__name__)


def _clean_json_response(text: str) -> str:
    """Strip markdown fences and whitespace from LLM JSON output."""
    text = text.strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0]
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0]
    return text.strip()


def _build_prompt(title: str, authors: List[str], doi: str, abstract: str, content: str) -> str:
    return f"""Extract scholarly paper metadata from the following content.

Title: {title}
Authors: {', '.join(authors)}
DOI: {doi}
Abstract: {abstract}

Content (truncated): {content[:3000]}

Return ONLY a JSON object:
{{"title": "...", "authors": ["..."], "doi": "...", "arxiv_id": null, "publication_year": 2023, "journal": "...", "abstract": "...", "keywords": ["..."]}}"""


def _coerce_year(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    try:
        return int(str(val).strip()[:4])
    except (ValueError, TypeError):
        return None


def _coerce_str_list(val: Any) -> List[str]:
    if not isinstance(val, list):
        return []
    return [str(item).strip() for item in val if item is not None and str(item).strip()]


def _parse_llm_metadata(
    raw: str,
    fallback_title: str,
    fallback_authors: List[str],
    fallback_doi: Optional[str],
) -> Optional[PaperMetadata]:
    try:
        d = json.loads(_clean_json_response(raw))
    except json.JSONDecodeError as e:
        logger.warning("Failed to parse LLM response: %s", e)
        return None

    if not isinstance(d, dict):
        logger.warning("LLM response JSON was not an object: %s", type(d).__name__)
        return None

    authors = _coerce_str_list(d.get("authors")) or list(fallback_authors)
    keywords = _coerce_str_list(d.get("keywords"))
    doi = clean_doi(d.get("doi")) or clean_doi(fallback_doi)
    title = d.get("title") if isinstance(d.get("title"), str) and d.get("title").strip() else fallback_title
    journal = d.get("journal") if isinstance(d.get("journal"), str) and d.get("journal").strip() else None
    abstract = d.get("abstract") if isinstance(d.get("abstract"), str) and d.get("abstract").strip() else None
    arxiv_id = d.get("arxiv_id") if isinstance(d.get("arxiv_id"), str) and d.get("arxiv_id").strip() else None

    return PaperMetadata(
        title=title.strip(),
        authors=authors,
        doi=doi,
        arxiv_id=arxiv_id,
        publication_year=_coerce_year(d.get("publication_year")),
        journal=journal,
        abstract=abstract,
        keywords=keywords,
    )


class OllamaClient:
    def __init__(self, config: Dict[str, Any]):
        self.base_url = str(config.get("ollama_base_url", "http://localhost:11434")).rstrip("/")
        self.model = config.get("ollama_model", "llama2")
        self.timeout = config.get("ollama_timeout", 60)
        self.ssl_verify = config.get("ssl_verify", True)

    def extract_metadata(
        self,
        content: str,
        title: str,
        authors: List[str],
        doi: Optional[str],
        abstract: Optional[str],
    ) -> Optional[PaperMetadata]:
        prompt = _build_prompt(title, authors, doi or "", abstract or "", content)
        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
                timeout=self.timeout,
                verify=self.ssl_verify,
            )
            resp.raise_for_status()
            raw = resp.json().get("response", "")
            return _parse_llm_metadata(raw, title, authors, doi)
        except Exception as e:
            logger.warning("Ollama extraction failed: %s", e)
            return None


class OpenAIClient:
    def __init__(self, config: Dict[str, Any]):
        self.api_key = config.get("openai_api_key") or os.environ.get("OPENAI_API_KEY")
        self.base_url = str(config.get("openai_base_url", "https://api.openai.com/v1")).rstrip("/")
        self.model = config.get("openai_model", "gpt-4o-mini")
        self.timeout = config.get("openai_timeout", 60)
        self.ssl_verify = config.get("ssl_verify", True)
        if not self.api_key:
            raise ValueError("openai_api_key is required for OpenAI client (or set OPENAI_API_KEY)")

    def extract_metadata(
        self,
        content: str,
        title: str,
        authors: List[str],
        doi: Optional[str],
        abstract: Optional[str],
    ) -> Optional[PaperMetadata]:
        prompt = _build_prompt(title, authors, doi or "", abstract or "", content)
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                },
                timeout=self.timeout,
                verify=self.ssl_verify,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"]
            return _parse_llm_metadata(raw, title, authors, doi)
        except Exception as e:
            logger.warning("OpenAI extraction failed: %s", e)
            return None
