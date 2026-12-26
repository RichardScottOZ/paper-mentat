"""Tests for CLI parsing and execution flow."""

from unittest.mock import patch

import pytest

from paper_mentat.cli import _parse_sources, main
from paper_mentat.models import OAColor, PaperMetadata, ProcessingResult, ProcessingState


def test_parse_sources_supports_space_and_comma():
    assert _parse_sources(["arxiv,openalex", "pmc"]) == ["arxiv", "openalex", "pmc"]
    with pytest.raises(ValueError):
        _parse_sources(["arxiv", "nonexistent"])


def test_cli_query_report_only_and_output_dir(tmp_path, capsys):
    sample = [
        ProcessingResult(
            url="https://arxiv.org/abs/2401.00001",
            state=ProcessingState.COMPLETED,
            metadata=PaperMetadata(
                title="CLI Test Paper",
                authors=["Ada Lovelace"],
                arxiv_id="2401.00001",
                oa_status=OAColor.GREEN,
                oa_url="https://arxiv.org/pdf/2401.00001.pdf",
            ),
        )
    ]

    with patch("paper_mentat.framework.AcademicPaperFramework.search_ad_hoc", return_value=sample):
        main(
            [
                "--query",
                "geology",
                "--sources",
                "arxiv",
                "--output-dir",
                str(tmp_path),
                "--report-only",
            ]
        )

    out = capsys.readouterr().out
    assert "Found 1 papers" in out
    assert "CLI Test Paper" in out
    # Seen papers file created in overridden output_dir, no JSON result written
    assert (tmp_path / ".seen_papers.json").exists()
    assert not list(tmp_path.glob("results_*.json"))


def test_cli_missing_config_exits_nonzero():
    with pytest.raises(SystemExit) as exc:
        main(["--config", "does_not_exist_12345.yaml", "--query", "test"])
    assert exc.value.code == 1


def test_cli_topics_small_max_results_never_passes_zero(tmp_path):
    sample = [
        ProcessingResult(
            url="https://example.org",
            state=ProcessingState.COMPLETED,
            metadata=PaperMetadata(title="Paper", oa_status=OAColor.GOLD, oa_url="https://example.org/p.pdf"),
        )
    ]
    with patch(
        "paper_mentat.framework.AcademicPaperFramework.search_by_topics", return_value=sample
    ) as mock_topics:
        main(
            [
                "--topics",
                "a",
                "b",
                "c",
                "--max-results",
                "2",
                "--output-dir",
                str(tmp_path),
                "--report-only",
            ]
        )

    assert mock_topics.call_args.args[1] == 1
