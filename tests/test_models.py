"""Tests for data models and normalization helpers."""

from paper_mentat.models import (
    OAColor,
    PaperMetadata,
    ProcessingResult,
    ProcessingState,
    clean_doi,
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
)


def test_clean_and_normalize_doi():
    assert clean_doi("https://doi.org/10.1016/J.OreGeoRev.2020.103456.") == "10.1016/J.OreGeoRev.2020.103456"
    assert clean_doi("http://dx.doi.org/10.1234/ABC;") == "10.1234/ABC"
    assert clean_doi("doi: 10.1234/ABC") == "10.1234/ABC"
    assert normalize_doi("https://doi.org/10.1234/ABC") == "10.1234/abc"
    assert normalize_doi("") is None
    assert normalize_doi(None) is None


def test_normalize_arxiv_id():
    assert normalize_arxiv_id("2301.12345v2") == "2301.12345"
    assert normalize_arxiv_id("arXiv:2301.12345v1.pdf") == "2301.12345"
    assert normalize_arxiv_id("hep-th/9901001v3") == "hep-th/9901001"
    assert normalize_arxiv_id(None) is None


def test_normalize_title():
    assert normalize_title("Deep Learning: A Survey!") == "deep learning a survey"
    assert normalize_title("  Deep   Learning — A   Survey  ") == "deep learning a survey"
    assert normalize_title("") == ""


def test_merge_from_fills_missing_without_clobbering():
    base = PaperMetadata(
        title="Mineral Prospectivity Mapping",
        authors=["Alice Smith"],
        doi="10.1016/j.oregeorev.2020.1",
        keywords=["geology"],
        oa_status=OAColor.UNKNOWN,
    )
    other = PaperMetadata(
        title="Other Title",
        authors=["Bob Jones"],
        doi="10.1016/j.oregeorev.2020.2",
        arxiv_id="2301.00001v1",
        publication_year=2023,
        journal="Ore Geology Reviews",
        abstract="An abstract.",
        keywords=["Geology", "ML"],
        oa_status=OAColor.GOLD,
        oa_url="https://example.org/paper.pdf",
        license="cc-by",
        source="openalex",
    )

    base.merge_from(other)

    assert base.title == "Mineral Prospectivity Mapping"
    assert base.authors == ["Alice Smith"]
    assert base.doi == "10.1016/j.oregeorev.2020.1"
    assert base.arxiv_id == "2301.00001v1"
    assert base.publication_year == 2023
    assert base.journal == "Ore Geology Reviews"
    assert base.abstract == "An abstract."
    assert base.keywords == ["geology", "ML"]
    assert base.oa_status == OAColor.GOLD
    assert base.oa_url == "https://example.org/paper.pdf"
    assert base.license == "cc-by"
    assert base.source == "openalex"


def test_to_dict_serializes_enums():
    meta = PaperMetadata(title="Test", oa_status=OAColor.HYBRID)
    res = ProcessingResult(url="https://example.org", state=ProcessingState.COMPLETED, metadata=meta)
    d = res.to_dict()
    assert d["state"] == "completed"
    assert d["metadata"]["oa_status"] == "hybrid"
