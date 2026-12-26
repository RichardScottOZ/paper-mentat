"""Tests for AcademicPaperFramework orchestration, dedup, PDF downloads, and persistence."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from paper_mentat.framework import AcademicPaperFramework, _extract_pdf_url_from_html, _sanitize_filename
from paper_mentat.models import OAColor, PaperMetadata, ProcessingResult, ProcessingState


def _make_framework(tmp_path: Path, **overrides) -> AcademicPaperFramework:
    cfg = {"output_dir": str(tmp_path), "rate_limit_per_second": 1000, **overrides}
    return AcademicPaperFramework(config_overrides=cfg)


def test_env_var_config_fallbacks(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_MENTAT_EMAIL", "env@example.com")
    monkeypatch.setenv("CORE_API_KEY", "core-env-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-key")

    fw = _make_framework(tmp_path)
    assert fw.config["contact_email"] == "env@example.com"
    assert fw.config["core_api_key"] == "core-env-key"
    assert fw.config["openai_api_key"] == "openai-env-key"
    assert fw.config["ssl_verify"] is True


def test_search_ad_hoc_dedupes_and_merges_across_sources(tmp_path):
    fw = _make_framework(tmp_path, sources=["arxiv", "crossref", "openalex"])

    arxiv_meta = PaperMetadata(
        title="Deep Learning in Geology",
        authors=["Alice"],
        doi="10.1234/Geo.2024",
        arxiv_id="2401.00001v1",
        oa_status=OAColor.GREEN,
        oa_url="https://arxiv.org/pdf/2401.00001v1.pdf",
        source="arxiv",
    )
    crossref_item = {
        "DOI": "10.1234/geo.2024",  # different case
        "title": ["Deep Learning in Geology"],
        "container-title": ["Computers & Geosciences"],
        "published-print": {"date-parts": [[2024]]},
        "abstract": "<jats:p>Detailed abstract.</jats:p>",
    }

    with patch.object(fw.api, "arxiv_search", return_value=[arxiv_meta]), patch.object(
        fw.api, "crossref_search", return_value=[crossref_item]
    ), patch.object(fw.api, "openalex_search", return_value=[]):
        results = fw.search_ad_hoc("deep learning geology", max_results=10)

    assert len(results) == 1
    meta = results[0].metadata
    assert meta is not None
    assert meta.oa_url == "https://arxiv.org/pdf/2401.00001v1.pdf"
    assert meta.journal == "Computers & Geosciences"
    assert meta.abstract == "Detailed abstract."
    assert meta.publication_year == 2024


def test_search_by_topics_deduplicates_across_topics(tmp_path):
    fw = _make_framework(tmp_path, sources=["arxiv"])
    shared = PaperMetadata(
        title="Shared Paper",
        arxiv_id="2401.99999v1",
        oa_status=OAColor.GREEN,
        oa_url="https://arxiv.org/pdf/2401.99999v1.pdf",
    )
    with patch.object(fw.api, "arxiv_search", return_value=[shared]):
        results = fw.search_by_topics(["topic 1", "topic 2"], max_results_per_topic=5)

    assert len(results) == 1


def test_process_doi_handles_none_component_and_openalex_fallback(tmp_path):
    fw = _make_framework(tmp_path)
    oalex_item = {
        "title": "Fallback Paper",
        "doi": "https://doi.org/10.1234/fig-1",
        "open_access": {"is_oa": True, "oa_status": "gold", "oa_url": "https://example.org/p.pdf"},
    }
    with patch.object(fw.api, "crossref_lookup_doi", return_value={"DOI": "10.1234/fig-1", "type": "component"}), patch.object(
        fw.api, "openalex_lookup_doi", return_value=oalex_item
    ):
        res = fw._process_entry("10.1234/fig-1")

    assert res.state == ProcessingState.COMPLETED
    assert res.metadata is not None
    assert res.metadata.title == "Fallback Paper"


def test_parse_paper_list_ignores_comments(tmp_path):
    paper_file = tmp_path / "papers.txt"
    paper_file.write_text(
        "# Comment with 10.1234/ignored and https://ignored.example.com\n"
        "10.1016/j.oregeorev.2020.1 # inline comment 10.9999/skip\n"
        "https://arxiv.org/abs/2301.12345\n"
        "https://doi.org/10.1016/j.oregeorev.2020.1\n",
        encoding="utf-8",
    )
    fw = _make_framework(tmp_path)
    entries = fw._parse_paper_list(str(paper_file))
    assert entries == ["10.1016/j.oregeorev.2020.1", "https://arxiv.org/abs/2301.12345"]


def test_process_url_fetches_arxiv_metadata(tmp_path):
    fw = _make_framework(tmp_path)
    meta = PaperMetadata(
        title="Real arXiv Title",
        authors=["Ada"],
        arxiv_id="2301.12345",
        oa_status=OAColor.GREEN,
        oa_url="https://arxiv.org/pdf/2301.12345.pdf",
    )
    with patch.object(fw.api, "arxiv_lookup", return_value=meta):
        res = fw._process_entry("https://arxiv.org/abs/2301.12345")

    assert res.state == ProcessingState.COMPLETED
    assert res.metadata is not None
    assert res.metadata.title == "Real arXiv Title"


def test_llm_enhancement_is_wired_and_preserves_oa_fields(tmp_path):
    fw = _make_framework(tmp_path, sources=["arxiv"])
    mock_llm = MagicMock()
    mock_llm.extract_metadata.return_value = PaperMetadata(
        title="LLM Title",
        keywords=["prospectivity", "gnn"],
        journal="AI Geo",
        oa_status=OAColor.CLOSED,
        oa_url="https://bad.example/overwrite",
    )
    fw.llm_client = mock_llm

    arxiv_meta = PaperMetadata(
        title="Original Title",
        arxiv_id="2402.00001",
        oa_status=OAColor.GREEN,
        oa_url="https://arxiv.org/pdf/2402.00001.pdf",
    )
    with patch.object(fw.api, "arxiv_search", return_value=[arxiv_meta]):
        results = fw.search_ad_hoc("gnn geology", max_results=5)

    assert len(results) == 1
    meta = results[0].metadata
    assert meta is not None
    assert meta.keywords == ["prospectivity", "gnn"]
    assert meta.journal == "AI Geo"
    # Authoritative OA fields were NOT overwritten by LLM
    assert meta.oa_status == OAColor.GREEN
    assert meta.oa_url == "https://arxiv.org/pdf/2402.00001.pdf"


def test_extract_pdf_url_from_html_and_sanitize_filename():
    html = """<html><head>
      <meta name="citation_pdf_url" content="/articles/123/download.pdf">
    </head></html>"""
    assert (
        _extract_pdf_url_from_html(html, "https://journal.example/articles/123")
        == "https://journal.example/articles/123/download.pdf"
    )
    assert _sanitize_filename('A:B/C*D?"E<F>G|H') == "ABCDEFGH"
    assert _sanitize_filename("!!!", fallback="10.1234/abc") == "10_1234_abc"


def _make_stream_response(status_code=200, content_type="application/pdf", chunks=None, url="https://example.org/p.pdf"):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = {"content-type": content_type}
    resp.url = url
    resp.iter_content.return_value = iter(chunks if chunks is not None else [b"%PDF-1.7\nbody"])
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def test_download_pdfs_validates_magic_bytes_resolves_landing_page_and_tracks_existing(tmp_path):
    fw = _make_framework(tmp_path)

    r1 = ProcessingResult(
        url="https://example.org/1",
        state=ProcessingState.COMPLETED,
        metadata=PaperMetadata(
            title="Landing Page Paper",
            doi="10.1234/landing",
            oa_status=OAColor.GOLD,
            oa_url="https://journal.example/article/1",
        ),
    )
    r2 = ProcessingResult(
        url="https://example.org/2",
        state=ProcessingState.COMPLETED,
        metadata=PaperMetadata(
            title="Fake PDF Paper",
            doi="10.1234/fake",
            oa_status=OAColor.GOLD,
            oa_url="https://journal.example/fake.pdf",
        ),
    )

    landing_resp = _make_stream_response(
        content_type="text/html; charset=utf-8",
        chunks=[b'<html><head><meta name="citation_pdf_url" content="/article/1.pdf"></head></html>'],
        url="https://journal.example/article/1",
    )
    real_pdf_resp = _make_stream_response(
        content_type="application/pdf",
        chunks=[b"%PDF-1.7\nhello pdf"],
        url="https://journal.example/article/1.pdf",
    )
    fake_pdf_resp = _make_stream_response(
        content_type="application/pdf",
        chunks=[b"<html>Not actually a PDF</html>"],
        url="https://journal.example/fake.pdf",
    )

    with patch.object(fw.api.session, "get", side_effect=[landing_resp, real_pdf_resp, fake_pdf_resp]):
        count = fw.download_pdfs([r1, r2])

    assert count == 1
    assert (tmp_path / "Landing Page Paper.pdf").read_bytes().startswith(b"%PDF-1.7")
    assert not (tmp_path / "Fake PDF Paper.pdf").exists()

    # Second run: already-existing PDF must STILL be recorded in _downloaded_keys for --new-only
    with patch.object(fw.api.session, "get") as mock_get:
        count_second = fw.download_pdfs([r1])
    assert count_second == 1
    assert mock_get.call_count == 0
    fw.mark_results_seen([r1, r2], downloaded_only=True)
    assert fw.filter_new([r1, r2]) == [r2]


def test_save_results_handles_unicode_utf8(tmp_path):
    fw = _make_framework(tmp_path)
    res = ProcessingResult(
        url="https://example.org",
        state=ProcessingState.COMPLETED,
        metadata=PaperMetadata(title="α-Quartz & Café Mineralogy — 日本語", authors=["Müller"]),
    )
    out = Path(fw.save_results([res], "unicode.json"))
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded[0]["metadata"]["title"] == "α-Quartz & Café Mineralogy — 日本語"
