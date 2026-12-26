"""Command-line interface for paper-mentat."""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from paper_mentat import AcademicPaperFramework
from paper_mentat.framework import ALL_SOURCES


def _configure_console_output() -> None:
    """Avoid UnicodeEncodeError on non-UTF-8 Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def _parse_sources(raw_sources: Optional[List[str]]) -> Optional[List[str]]:
    if not raw_sources:
        return None
    parsed: List[str] = []
    for item in raw_sources:
        for part in item.split(","):
            s = part.strip().lower()
            if s:
                parsed.append(s)
    invalid = [s for s in parsed if s not in ALL_SOURCES]
    if invalid:
        raise ValueError(
            f"Unknown source(s): {', '.join(invalid)}. Choose from: {', '.join(ALL_SOURCES)}"
        )
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="paper-mentat: Search, verify OA status, and retrieve academic papers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  %(prog)s --query "machine learning mineral exploration"
  %(prog)s --topics "geophysics" "remote sensing"
  %(prog)s --paper-list mineral_exploration_papers.txt
  %(prog)s --config config.yaml
  %(prog)s --query "deep learning geology" --sources arxiv openalex --download-pdfs
""",
    )
    # Input modes
    parser.add_argument("--query", help="Ad-hoc search query")
    parser.add_argument("--topics", nargs="+", help="Topic-based search")
    parser.add_argument("--paper-list", help="File of DOIs/URLs to process")
    parser.add_argument("--config", help="YAML config file")

    # Options
    parser.add_argument("--max-results", type=int, default=50, help="Max results (default: 50)")
    parser.add_argument(
        "--sources",
        nargs="+",
        help=f"Sources to search (space or comma separated: {', '.join(ALL_SOURCES)})",
    )
    parser.add_argument("--output-dir", help="Directory for saved JSON results and PDFs")
    parser.add_argument("--output", help="Output JSON filename")
    parser.add_argument("--download-pdfs", action="store_true", help="Download OA PDFs")
    parser.add_argument("--new-only", action="store_true", help="Only show papers not seen in previous runs")
    parser.add_argument("--report-only", action="store_true", help="Print report only, don't save JSON")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    # LLM options
    parser.add_argument("--enable-llm", action="store_true", help="Enable LLM metadata enhancement")
    parser.add_argument("--llm-provider", choices=["ollama", "openai"], help="LLM provider")
    parser.add_argument("--ollama-model", help="Ollama model name")
    parser.add_argument("--ollama-base-url", help="Ollama API URL")

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    _configure_console_output()
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.config and not Path(args.config).exists():
        print(f"Error: Config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    try:
        sources = _parse_sources(args.sources)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)

    overrides: Dict[str, Any] = {}
    if args.output_dir:
        overrides["output_dir"] = args.output_dir
    if sources is not None:
        overrides["sources"] = sources
    if args.enable_llm:
        overrides["enable_llm_enhancement"] = True
    if args.llm_provider:
        overrides["llm_provider"] = args.llm_provider
    if args.ollama_model:
        overrides["ollama_model"] = args.ollama_model
    if args.ollama_base_url:
        overrides["ollama_base_url"] = args.ollama_base_url

    framework = AcademicPaperFramework(args.config, config_overrides=overrides)

    # Run search
    results = []
    if args.query:
        print(f"Searching: {args.query}")
        results = framework.search_ad_hoc(args.query, args.max_results, sources=sources)
    elif args.topics:
        print(f"Searching topics: {args.topics}")
        per_topic = max(1, args.max_results // len(args.topics))
        results = framework.search_by_topics(args.topics, per_topic, sources=sources)
    elif args.paper_list:
        path = Path(args.paper_list)
        if not path.exists():
            print(f"Error: File not found: {args.paper_list}", file=sys.stderr)
            sys.exit(1)
        print(f"Processing: {args.paper_list}")
        results = framework.process_paper_list(args.paper_list)
    elif framework.config.get("topics_of_interest"):
        topics = framework.config["topics_of_interest"]
        print(f"Searching configured topics ({len(topics)} topics)")
        results = framework.search_by_topics(topics, args.max_results, sources=sources)
    else:
        print("Error: Specify --query, --topics, --paper-list, or use --config with topics_of_interest")
        sys.exit(1)

    if not results:
        print("No results found.")
        sys.exit(1)

    # Filter to new only
    if args.new_only:
        all_count = len(results)
        results = framework.filter_new(results)
        print(f"Found {len(results)} new papers (filtered from {all_count})")
        if not results:
            print("No new papers since last run.")
            sys.exit(0)

    # Report
    print(f"\nFound {len(results)} papers\n")
    print(framework.generate_report(results))

    # Download PDFs
    if args.download_pdfs:
        count = framework.download_pdfs(results)
        print(f"\nDownloaded {count} PDFs to {framework.config['output_dir']}/")

    # Save results
    if not args.report_only:
        out = framework.save_results(results, args.output)
        print(f"\nResults saved to: {out}")

    # Mark as seen for future --new-only runs
    framework.mark_results_seen(results, downloaded_only=args.download_pdfs)

    # Sample output
    print("\nSample Results:")
    shown = 0
    for r in results:
        if shown >= 5:
            break
        if r.metadata and r.metadata.title:
            shown += 1
            m = r.metadata
            oa_tag = f" [{m.oa_status.value}]" if m.oa_status else ""
            print(f"  {shown}. {m.title}{oa_tag}")
            if m.authors:
                print(f"     Authors: {', '.join(m.authors[:3])}")
            if m.doi:
                print(f"     DOI: {m.doi}")
            if m.oa_url:
                print(f"     PDF: {m.oa_url}")
            print()


if __name__ == "__main__":
    main()
