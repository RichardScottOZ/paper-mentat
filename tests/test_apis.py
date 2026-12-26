"""Tests for ScholarlyAPIClient parsing, retries, and throttling."""

from unittest.mock import MagicMock, patch

import requests

from paper_mentat.apis import ScholarlyAPIClient, _format_arxiv_query, _reconstruct_openalex_abstract
from paper_mentat.models import OAColor


def _make_response(status_code=200, json_data=None, content=b"", headers=None):
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.content = content
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON")
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}")
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_crossref_to_metadata_strips_jats_and_skips_components():
    item = {
        "DOI": "10.1234/test.1",
        "title": ["Deep Learning &amp; Geology\n"],
        "author": [{"given": "Ada", "family": "Lovelace"}],
        "published-online": {"date-parts": [[2024, 5, 1]]},
        "container-title": ["Computers &amp; Geosciences"],
        "abstract": "<jats:p>We apply <jats:italic>ML</jats:italic> to &amp; exploration.</jats:p>",
    }
    meta = ScholarlyAPIClient.crossref_to_metadata(item)
    assert meta is not None
    assert meta.title == "Deep Learning & Geology"
    assert meta.authors == ["Ada Lovelace"]
    assert meta.publication_year == 2024
    assert meta.journal == "Computers & Geosciences"
    assert meta.abstract == "We apply ML to & exploration."
    assert meta.source == "crossref"

    # Non-article figure / component entries return None
    assert ScholarlyAPIClient.crossref_to_metadata({"DOI": "10.1234/test/fig-1", "title": ["Fig 1"]}) is None
    assert ScholarlyAPIClient.crossref_to_metadata({"DOI": "10.1234/test.2", "type": "component"}) is None


def test_unpaywall_oa_info_prefers_pdf_across_locations():
    data = {
        "is_oa": True,
        "oa_status": "hybrid",
        "best_oa_location": {"url": "https://publisher.example/landing", "url_for_pdf": None, "license": "cc-by"},
        "oa_locations": [
            {"url": "https://publisher.example/landing", "url_for_pdf": None},
            {"url": "https://repo.example/1", "url_for_pdf": "https://repo.example/1.pdf"},
        ],
    }
    info = ScholarlyAPIClient.unpaywall_oa_info(data)
    assert info["status"] == OAColor.HYBRID
    assert info["url"] == "https://repo.example/1.pdf"
    assert info["license"] == "cc-by"

    closed = ScholarlyAPIClient.unpaywall_oa_info({"is_oa": False})
    assert closed["status"] == OAColor.CLOSED
    assert closed["url"] is None


def test_openalex_to_metadata_extracts_real_oa_color_pdf_and_abstract():
    item = {
        "title": "Prospectivity Mapping",
        "doi": "https://doi.org/10.1000/xyz",
        "publication_year": 2023,
        "authorships": [{"author": {"display_name": "Jane Doe"}}],
        "primary_location": {"source": {"display_name": "Geoscience Frontiers"}},
        "open_access": {"is_oa": True, "oa_status": "gold", "oa_url": "https://journal.example/landing"},
        "best_oa_location": {"pdf_url": "https://journal.example/paper.pdf", "license": "cc-by"},
        "abstract_inverted_index": {"Machine": [0], "learning": [1], "for": [2], "geology.": [3]},
    }
    meta = ScholarlyAPIClient.openalex_to_metadata(item)
    assert meta.doi == "10.1000/xyz"
    assert meta.oa_status == OAColor.GOLD
    assert meta.oa_url == "https://journal.example/paper.pdf"
    assert meta.license == "cc-by"
    assert meta.abstract == "Machine learning for geology."
    assert meta.source == "openalex"


def test_reconstruct_openalex_abstract_handles_empty():
    assert _reconstruct_openalex_abstract(None) is None
    assert _reconstruct_openalex_abstract({}) is None


def test_arxiv_query_formatting_and_xml_parsing():
    assert _format_arxiv_query("machine learning geology") == "all:machine AND all:learning AND all:geology"
    assert _format_arxiv_query('"deep learning" geology') == 'all:"deep learning" AND all:geology'
    assert _format_arxiv_query("ti:geology AND au:smith") == "ti:geology AND au:smith"

    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/2401.12345v1</id>
        <published>2024-01-15T00:00:00Z</published>
        <title>Neural Networks
          for Ore Modeling</title>
        <summary>  A summary   text.  </summary>
        <author><name>Grace Hopper</name></author>
        <arxiv:doi>10.1000/arxiv.doi</arxiv:doi>
      </entry>
    </feed>"""

    client = ScholarlyAPIClient({"rate_limit_per_second": 1000})
    with patch.object(client.session, "get", return_value=_make_response(200, content=xml)):
        results = client.arxiv_search("ore modeling", max_results=5)

    assert len(results) == 1
    meta = results[0]
    assert meta.title == "Neural Networks for Ore Modeling"
    assert meta.authors == ["Grace Hopper"]
    assert meta.arxiv_id == "2401.12345v1"
    assert meta.doi == "10.1000/arxiv.doi"
    assert meta.publication_year == 2024
    assert meta.oa_url == "https://arxiv.org/pdf/2401.12345v1.pdf"
    assert meta.oa_status == OAColor.GREEN


def test_core_search_uses_bearer_and_cleans_doi():
    client = ScholarlyAPIClient({"core_api_key": "secret", "rate_limit_per_second": 1000})
    payload = {
        "results": [
            {
                "title": "Core Paper",
                "authors": [{"name": "Author One"}, {"name": ""}],
                "doi": "https://doi.org/10.5555/core1",
                "yearPublished": 2022,
                "publisher": "MDPI",
                "downloadUrl": "https://core.ac.uk/download/1.pdf",
            }
        ]
    }
    mock_get = MagicMock(return_value=_make_response(200, json_data=payload))
    with patch.object(client.session, "get", mock_get):
        results = client.core_search("mineral exploration", max_results=5)

    assert len(results) == 1
    assert results[0].doi == "10.5555/core1"
    assert results[0].authors == ["Author One"]
    assert mock_get.call_args.kwargs["headers"] == {"Authorization": "Bearer secret"}
    assert mock_get.call_args.kwargs["params"]["q"] == '"mineral exploration"~10'


def test_pmc_search_metadata():
    client = ScholarlyAPIClient({"contact_email": "me@example.com", "rate_limit_per_second": 1000})
    esearch_resp = _make_response(200, json_data={"esearchresult": {"idlist": ["1234567"]}})
    esummary_resp = _make_response(
        200,
        json_data={
            "result": {
                "1234567": {
                    "title": "PMC Geology Study",
                    "authors": [{"name": "Smith J"}],
                    "articleids": [{"idtype": "doi", "value": "10.1000/pmc1"}],
                    "pubdate": "2023 Mar",
                    "fulljournalname": "PLOS ONE",
                }
            }
        },
    )
    with patch.object(client.session, "get", side_effect=[esearch_resp, esummary_resp]):
        results = client.pmc_search_metadata("geology", max_results=5)

    assert len(results) == 1
    meta = results[0]
    assert meta.title == "PMC Geology Study"
    assert meta.doi == "10.1000/pmc1"
    assert meta.publication_year == 2023
    assert meta.oa_url == "https://pmc.ncbi.nlm.nih.gov/articles/PMC1234567/pdf/"


def test_retries_on_429_and_503_with_retry_after():
    client = ScholarlyAPIClient({"rate_limit_per_second": 1000, "max_retries": 2, "backoff_factor": 0.01})
    r429 = _make_response(429, headers={"Retry-After": "0.01"})
    r503 = _make_response(503)
    rok = _make_response(200, json_data={"message": {"items": []}})

    with patch("paper_mentat.apis.time.sleep") as mock_sleep, patch.object(
        client.session, "get", side_effect=[r429, r503, rok]
    ) as mock_get:
        items = client.crossref_search("test")

    assert items == []
    assert mock_get.call_count == 3
    assert mock_sleep.call_count >= 2


def test_does_not_retry_on_404():
    client = ScholarlyAPIClient({"rate_limit_per_second": 1000, "max_retries": 3, "backoff_factor": 0.01})
    r404 = _make_response(404)

    with patch.object(client.session, "get", return_value=r404) as mock_get:
        assert client.crossref_lookup_doi("10.1234/missing") is None
    assert mock_get.call_count == 1
