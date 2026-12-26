# paper-mentat

Search, verify open access status, and retrieve academic papers using scholarly APIs (CORE.ac.uk, arXiv, Crossref, OpenAlex, Unpaywall, and PubMed Central) with optional LLM-enhanced metadata extraction.

## Install

```bash
pip install -e .
```

Or install runtime dependencies directly:

```bash
pip install -r requirements.txt
```

For development and running tests:

```bash
pip install -e ".[dev]"
```

## Quick Start

```bash
# Search for papers across all configured sources
paper-mentat --query "machine learning mineral exploration"

# Search specific sources only
paper-mentat --query "deep learning geology" --sources arxiv openalex

# Search multiple topics
paper-mentat --topics "geophysics" "remote sensing" "geochemistry"

# Process a list of DOIs/URLs
paper-mentat --paper-list mineral_exploration_papers.txt

# Download open access PDFs and only keep papers unseen in previous runs
paper-mentat --config config.yaml --new-only --download-pdfs
```

Or run directly as a module:

```bash
python -m paper_mentat.cli --query "machine learning mineral exploration"
```

## Configuration

Edit `config.yaml` or configure secrets via environment variables:

```yaml
# Your email - needed for Unpaywall API and polite pool access
contact_email: ""

# CORE.ac.uk API key (optional; register at https://core.ac.uk/services/api)
core_api_key: ""

# Keep true unless behind a corporate proxy with custom certificates
ssl_verify: true

# Sources to query
sources:
  - core
  - arxiv
  - crossref
  - openalex
  - pmc

# Topics for batch search
topics_of_interest:
  - "machine learning mineral exploration"
  - "deep learning geoscience"

output_dir: "results"
```

### Environment Variables

When left blank in `config.yaml`, these environment variables are read automatically:

- `PAPER_MENTAT_EMAIL` or `CONTACT_EMAIL` -> `contact_email` (enables Unpaywall OA lookups and Crossref/OpenAlex polite pools)
- `CORE_API_KEY` -> `core_api_key` (enables CORE.ac.uk full-text search)
- `OPENAI_API_KEY` -> `openai_api_key` (for OpenAI LLM enhancement)

## How It Works

1. **Search** across CORE.ac.uk, arXiv, Crossref, OpenAlex, and PubMed Central with per-host rate limiting and automatic retries on `429` / `5xx` errors
2. **Deduplicate & merge** records across sources and topics by canonical DOI, arXiv ID, and title while preserving the richest metadata
3. **Verify OA status** via Unpaywall (primary, when `contact_email` is set) with OpenAlex fallback
4. **Download PDFs** from verified open access sources, resolving `citation_pdf_url` landing pages, verifying `%PDF-` headers, and writing atomically
5. **Track seen papers** in `<output_dir>/.seen_papers.json` for `--new-only` incremental runs
6. **Save results** as UTF-8 JSON with full metadata

### Paper List Format

Text files with DOIs and/or URLs, one per line. Comment lines starting with `#` are ignored:

```text
# Machine Learning in Mineral Exploration
10.1016/j.oregeorev.2018.12.018
10.1016/j.oregeorev.2019.103107

# arXiv papers
https://arxiv.org/abs/1901.01234
```

## Python API Usage

```python
from paper_mentat import AcademicPaperFramework

fw = AcademicPaperFramework("config.yaml")

# Search
results = fw.search_ad_hoc("machine learning mineral exploration", max_results=20)

# Filter to papers unseen in prior runs
results = fw.filter_new(results)

# Process DOI/URL list
list_results = fw.process_paper_list("papers.txt")

# Download PDFs
fw.download_pdfs(results)

# Save & report
fw.save_results(results, "output.json")
print(fw.generate_report(results))
```

## Optional: LLM Enhancement

Enable Ollama or OpenAI to fill in missing keywords, abstracts, journals, or publication years without overwriting authoritative DOI/OA fields:

```bash
paper-mentat --query "AI geology" --enable-llm --ollama-model llama2
```

## CLI Options

```text
--query TEXT              Ad-hoc search query
--topics TEXT [TEXT]      Topic-based search
--paper-list FILE         File of DOIs/URLs
--config FILE             YAML config file
--max-results N           Max results (default: 50)
--sources SRC [SRC ...]   Sources to query (core, arxiv, crossref, openalex, pmc)
--output-dir DIR          Output directory for JSON and PDFs
--output FILE             Output JSON filename
--download-pdfs           Download open access PDFs
--new-only                Only include papers not seen in previous runs
--report-only             Print report, don't save JSON
--enable-llm              Enable LLM metadata enhancement
--llm-provider            ollama or openai
--ollama-model            Ollama model name
--ollama-base-url         Ollama API URL
-v, --verbose             Debug logging
```

## Testing

```bash
pytest
```

## License

MIT
