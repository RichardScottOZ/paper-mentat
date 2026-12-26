"""Main framework: orchestrates search, OA verification, and PDF retrieval."""

import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urljoin

import yaml

from .apis import ScholarlyAPIClient
from .models import (
    OAColor,
    PaperMetadata,
    ProcessingResult,
    ProcessingState,
    clean_doi,
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
)

logger = logging.getLogger(__name__)

ALL_SOURCES = ("core", "arxiv", "crossref", "openalex", "pmc")

DEFAULT_CONFIG: Dict[str, Any] = {
    "rate_limit_per_second": 1,
    "max_retries": 3,
    "backoff_factor": 0.5,
    "timeout": 30,
    "ssl_verify": True,
    "user_agent": "paper-mentat/0.2.0 (research-agent)",
    "contact_email": "",
    "core_api_key": "",
    "sources": list(ALL_SOURCES),
    "output_dir": "results",
    "save_pdfs": True,
    "topics_of_interest": [],
    "paper_lists": [],
    "enable_llm_enhancement": False,
    "llm_provider": "ollama",
    "ollama_base_url": "http://localhost:11434",
    "ollama_model": "llama2",
    "ollama_timeout": 60,
    "openai_model": "gpt-4o-mini",
    "openai_base_url": "https://api.openai.com/v1",
    "openai_timeout": 60,
}

_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


class _PDFMetaHTMLParser(HTMLParser):
    """Lightweight stdlib HTML parser to extract PDF links from scholarly landing pages."""

    def __init__(self) -> None:
        super().__init__()
        self.pdf_urls: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
        tag_lower = tag.lower()
        if tag_lower == "meta":
            name = attr_map.get("name", "").lower()
            content = attr_map.get("content", "")
            if name in ("citation_pdf_url", "wkhealth_pdf_url") and content:
                self.pdf_urls.append(content)
        elif tag_lower == "link":
            rel = attr_map.get("rel", "").lower()
            link_type = attr_map.get("type", "").lower()
            href = attr_map.get("href", "")
            if "alternate" in rel and "pdf" in link_type and href:
                self.pdf_urls.append(href)


def _extract_pdf_url_from_html(html_text: str, base_url: str) -> Optional[str]:
    """Find a direct PDF URL declared in HTML meta/link tags."""
    parser = _PDFMetaHTMLParser()
    try:
        parser.feed(html_text)
    except Exception:
        return None
    for candidate in parser.pdf_urls:
        resolved = urljoin(base_url, candidate)
        if resolved.startswith(("http://", "https://")):
            return resolved
    return None


def _sanitize_filename(title: Optional[str], fallback: str = "paper") -> str:
    """Create a cross-platform safe filename stem (no extension)."""
    raw = title or ""
    # Strip Windows-forbidden and control characters, keep Unicode word chars, spaces, hyphens
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", raw)
    cleaned = re.sub(r"[^\w\s-]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-")[:80].strip(" .-")
    if not cleaned:
        cleaned = re.sub(r"[^\w-]", "_", fallback)[:80].strip("_") or "paper"
    return cleaned


class AcademicPaperFramework:
    def __init__(
        self,
        config_path: Optional[str] = None,
        config_overrides: Optional[Dict[str, Any]] = None,
    ):
        self.config = dict(DEFAULT_CONFIG)
        if config_path and os.path.exists(config_path):
            with open(config_path, encoding="utf-8") as f:
                self.config.update(yaml.safe_load(f) or {})

        # Environment variable fallbacks when config values are unset/empty
        if not self.config.get("contact_email"):
            env_email = os.environ.get("PAPER_MENTAT_EMAIL") or os.environ.get("CONTACT_EMAIL")
            if env_email:
                self.config["contact_email"] = env_email.strip()
        if not self.config.get("core_api_key"):
            env_core = os.environ.get("CORE_API_KEY")
            if env_core:
                self.config["core_api_key"] = env_core.strip()
        if not self.config.get("openai_api_key"):
            env_openai = os.environ.get("OPENAI_API_KEY")
            if env_openai:
                self.config["openai_api_key"] = env_openai.strip()

        if config_overrides:
            self.config.update(config_overrides)

        self.api = ScholarlyAPIClient(self.config)
        self.seen_file = Path(self.config.get("output_dir", "results")) / ".seen_papers.json"
        self.seen_keys = self._load_seen()
        self._downloaded_keys: Set[str] = set()
        self.llm_client = None
        if self.config.get("enable_llm_enhancement"):
            self._setup_llm()

    def _setup_llm(self) -> None:
        provider = self.config.get("llm_provider", "ollama")
        try:
            if provider == "ollama":
                from .llm import OllamaClient

                self.llm_client = OllamaClient(self.config)
            elif provider == "openai":
                from .llm import OpenAIClient

                self.llm_client = OpenAIClient(self.config)
            else:
                logger.warning("Unknown llm_provider: %s", provider)
                self.llm_client = None
        except Exception as e:
            logger.warning("LLM setup failed: %s", e)
            self.llm_client = None

    def _load_seen(self) -> Set[str]:
        if self.seen_file.exists():
            try:
                data = json.loads(self.seen_file.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return {str(k) for k in data}
            except (json.JSONDecodeError, OSError):
                pass
        return set()

    def _save_seen(self) -> None:
        self.seen_file.parent.mkdir(parents=True, exist_ok=True)
        self.seen_file.write_text(json.dumps(sorted(self.seen_keys), indent=2), encoding="utf-8")

    def _make_key(self, meta: PaperMetadata) -> str:
        norm_doi = normalize_doi(meta.doi)
        if norm_doi:
            return f"doi:{norm_doi}"
        norm_arxiv = normalize_arxiv_id(meta.arxiv_id)
        if norm_arxiv:
            return f"arxiv:{norm_arxiv}"
        return f"title:{normalize_title(meta.title)}"

    @staticmethod
    def _legacy_keys(meta: PaperMetadata) -> List[str]:
        keys: List[str] = []
        if meta.doi:
            keys.append(meta.doi)
            cleaned = clean_doi(meta.doi)
            if cleaned:
                keys.append(cleaned)
                keys.append(cleaned.lower())
        if meta.arxiv_id:
            keys.append(meta.arxiv_id)
        if meta.title:
            keys.append(meta.title.lower().strip())
        return keys

    def _is_new(self, meta: PaperMetadata) -> bool:
        if self._make_key(meta) in self.seen_keys:
            return False
        for legacy in self._legacy_keys(meta):
            if legacy in self.seen_keys:
                return False
        return True

    def _mark_seen(self, meta: PaperMetadata) -> None:
        self.seen_keys.add(self._make_key(meta))

    # ── Deduplication & LLM enrichment helpers ────────────────────────

    @staticmethod
    def _metadata_identifiers(meta: PaperMetadata) -> List[str]:
        ids: List[str] = []
        norm_doi = normalize_doi(meta.doi)
        if norm_doi:
            ids.append(f"doi:{norm_doi}")
        norm_arxiv = normalize_arxiv_id(meta.arxiv_id)
        if norm_arxiv:
            ids.append(f"arxiv:{norm_arxiv}")
        norm_title = normalize_title(meta.title)
        if norm_title and norm_title != "unknown":
            ids.append(f"title:{norm_title}")
        return ids

    @classmethod
    def _dedupe_and_merge(cls, results: List[ProcessingResult]) -> List[ProcessingResult]:
        """Deduplicate results across sources/topics while merging complementary metadata."""
        merged: List[ProcessingResult] = []
        id_index: Dict[str, ProcessingResult] = {}

        for res in results:
            if not res.metadata:
                merged.append(res)
                continue

            ids = cls._metadata_identifiers(res.metadata)
            existing: Optional[ProcessingResult] = None
            for ident in ids:
                if ident in id_index:
                    existing = id_index[ident]
                    break

            if existing and existing.metadata:
                existing.metadata.merge_from(res.metadata)
                if not existing.url and res.url:
                    existing.url = res.url
                if existing.metadata.oa_url and existing.state != ProcessingState.COMPLETED:
                    existing.state = ProcessingState.COMPLETED
                for ident in cls._metadata_identifiers(existing.metadata):
                    id_index[ident] = existing
            else:
                merged.append(res)
                for ident in ids:
                    id_index[ident] = res

        return merged

    def _enhance_with_llm(self, meta: PaperMetadata, content: str = "") -> PaperMetadata:
        """Optionally enrich missing metadata fields via the configured LLM client."""
        if not self.llm_client:
            return meta
        needs_enrichment = (
            not meta.keywords
            or not meta.abstract
            or not meta.journal
            or meta.publication_year is None
        )
        if not needs_enrichment:
            return meta

        text = content or meta.abstract or meta.title
        extracted = self.llm_client.extract_metadata(
            content=text,
            title=meta.title,
            authors=meta.authors,
            doi=meta.doi,
            abstract=meta.abstract,
        )
        if extracted:
            # Never overwrite authoritative OA or DOI info from scholarly APIs
            extracted.oa_status = None
            extracted.oa_url = None
            extracted.license = None
            meta.merge_from(extracted)
        return meta

    # ── Search methods ────────────────────────────────────────────────

    def _active_sources(self, sources: Optional[List[str]] = None) -> List[str]:
        requested = sources if sources is not None else self.config.get("sources", list(ALL_SOURCES))
        normalized = [s.strip().lower() for s in requested if s and s.strip().lower() in ALL_SOURCES]
        return normalized or list(ALL_SOURCES)

    def search_ad_hoc(
        self,
        query: str,
        max_results: int = 50,
        sources: Optional[List[str]] = None,
    ) -> List[ProcessingResult]:
        """Search across configured scholarly APIs, merge duplicates, and verify OA status."""
        logger.info("Ad-hoc search: %s", query)
        active = self._active_sources(sources)

        # Effective source count for per-source quota (don't penalize quota if CORE key is unset)
        effective_count = len(active)
        if "core" in active and not self.config.get("core_api_key"):
            effective_count = max(effective_count - 1, 1)
        per_source = max((max_results + effective_count - 1) // effective_count, 5)

        # Clean query for APIs that don't support CORE/Elasticsearch field syntax
        plain_query = re.sub(r"(title|fullText|authors|doi|year):\(([^)]+)\)", r"\2", query)
        plain_query = re.sub(r"\b(AND|OR|NOT)\b", " ", plain_query)
        plain_query = re.sub(r"\s+", " ", plain_query).strip()

        raw_results: List[ProcessingResult] = []

        if "core" in active:
            for meta in self.api.core_search(query, per_source):
                raw_results.append(
                    ProcessingResult(
                        url=meta.oa_url or (f"https://doi.org/{meta.doi}" if meta.doi else ""),
                        state=ProcessingState.COMPLETED if meta.oa_url else ProcessingState.METADATA_EXTRACTED,
                        metadata=meta,
                    )
                )

        if "arxiv" in active:
            for meta in self.api.arxiv_search(plain_query, per_source):
                raw_results.append(
                    ProcessingResult(
                        url=f"https://arxiv.org/abs/{meta.arxiv_id}" if meta.arxiv_id else "",
                        state=ProcessingState.COMPLETED,
                        metadata=meta,
                    )
                )

        if "crossref" in active:
            for item in self.api.crossref_search(plain_query, per_source):
                meta = ScholarlyAPIClient.crossref_to_metadata(item)
                if not meta:
                    continue
                raw_results.append(
                    ProcessingResult(
                        url=f"https://doi.org/{meta.doi}" if meta.doi else "",
                        state=ProcessingState.METADATA_EXTRACTED,
                        metadata=meta,
                    )
                )

        if "openalex" in active:
            for item in self.api.openalex_search(plain_query, per_source):
                meta = ScholarlyAPIClient.openalex_to_metadata(item)
                raw_results.append(
                    ProcessingResult(
                        url=f"https://doi.org/{meta.doi}" if meta.doi else (meta.oa_url or ""),
                        state=ProcessingState.COMPLETED if meta.oa_url else ProcessingState.METADATA_EXTRACTED,
                        metadata=meta,
                    )
                )

        if "pmc" in active:
            for meta in self.api.pmc_search_metadata(plain_query, per_source):
                raw_results.append(
                    ProcessingResult(
                        url=meta.oa_url or (f"https://doi.org/{meta.doi}" if meta.doi else ""),
                        state=ProcessingState.COMPLETED if meta.oa_url else ProcessingState.METADATA_EXTRACTED,
                        metadata=meta,
                    )
                )

        # Deduplicate & merge before OA enrichment to avoid redundant Unpaywall/OpenAlex calls
        merged = self._dedupe_and_merge(raw_results)[:max_results]

        for r in merged:
            if not r.metadata:
                continue
            if r.metadata.doi and (
                not r.metadata.oa_url
                or r.metadata.oa_status in (None, OAColor.UNKNOWN)
            ):
                r.metadata = self._enrich_oa(r.metadata)
            if self.llm_client:
                r.metadata = self._enhance_with_llm(r.metadata)
            if r.metadata.oa_url:
                r.state = ProcessingState.COMPLETED
            elif r.state != ProcessingState.FAILED:
                r.state = ProcessingState.METADATA_EXTRACTED

        return merged

    def filter_new(self, results: List[ProcessingResult]) -> List[ProcessingResult]:
        """Filter to only papers not seen in previous runs."""
        new = [r for r in results if r.metadata and self._is_new(r.metadata)]
        logger.info("Filtered %d -> %d new papers", len(results), len(new))
        return new

    def mark_results_seen(self, results: List[ProcessingResult], downloaded_only: bool = False) -> None:
        """Mark results as seen and persist to disk."""
        for r in results:
            if r.metadata:
                key = self._make_key(r.metadata)
                if downloaded_only and key not in self._downloaded_keys:
                    continue
                self.seen_keys.add(key)
        self._save_seen()

    def search_by_topics(
        self,
        topics: List[str],
        max_results_per_topic: int = 20,
        sources: Optional[List[str]] = None,
    ) -> List[ProcessingResult]:
        all_results: List[ProcessingResult] = []
        for topic in topics:
            logger.info("Topic search: %s", topic)
            all_results.extend(self.search_ad_hoc(topic, max_results_per_topic, sources=sources))
        return self._dedupe_and_merge(all_results)

    # ── Paper list processing ─────────────────────────────────────────

    def process_paper_list(self, file_path: str) -> List[ProcessingResult]:
        """Process a file of DOIs and URLs."""
        logger.info("Processing paper list: %s", file_path)
        entries = self._parse_paper_list(file_path)
        results: List[ProcessingResult] = []
        for entry in entries:
            result = self._process_entry(entry)
            results.append(result)
        return results

    def _parse_paper_list(self, file_path: str) -> List[str]:
        if not os.path.exists(file_path):
            logger.error("File not found: %s", file_path)
            return []
        with open(file_path, encoding="utf-8") as f:
            lines = f.readlines()

        # Filter out full-line comments and inline whitespace-preceded comments
        active_lines: List[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            active_lines.append(re.sub(r"\s+#.*$", "", stripped))
        text = "\n".join(active_lines)

        entries: List[str] = []
        # Extract DOIs
        for doi in re.findall(r"10\.\d{4,9}/[^\s]+", text):
            cleaned = clean_doi(doi)
            if cleaned:
                entries.append(cleaned)
        # Extract URLs (that aren't already doi.org links)
        for url in re.findall(r"https?://[^\s<>\"]+", text):
            url = url.rstrip(".,;)")
            if "doi.org" not in url.lower():
                entries.append(url)
        return list(dict.fromkeys(entries))

    def _process_entry(self, entry: str) -> ProcessingResult:
        start = time.time()
        try:
            if entry.startswith(("http://", "https://")):
                return self._process_url(entry, start)
            return self._process_doi(entry, start)
        except Exception as e:
            logger.error("Error processing %s: %s", entry, e)
            return ProcessingResult(
                url=entry,
                state=ProcessingState.FAILED,
                error_message=str(e),
                processing_time=time.time() - start,
            )

    def _process_doi(self, doi: str, start: float) -> ProcessingResult:
        cleaned = clean_doi(doi) or doi
        meta: Optional[PaperMetadata] = None

        item = self.api.crossref_lookup_doi(cleaned)
        if item:
            meta = ScholarlyAPIClient.crossref_to_metadata(item)

        # Fallback to OpenAlex if Crossref lookup missed or returned a non-article component
        if not meta:
            oalex = self.api.openalex_lookup_doi(cleaned)
            if oalex:
                meta = ScholarlyAPIClient.openalex_to_metadata(oalex)

        if not meta:
            return ProcessingResult(
                url=f"https://doi.org/{cleaned}",
                state=ProcessingState.FAILED,
                error_message="DOI not found in Crossref or OpenAlex",
                processing_time=time.time() - start,
            )

        meta = self._enrich_oa(meta)
        if self.llm_client:
            meta = self._enhance_with_llm(meta)
        state = ProcessingState.COMPLETED if meta.oa_url else ProcessingState.METADATA_EXTRACTED
        return ProcessingResult(
            url=f"https://doi.org/{cleaned}",
            state=state,
            metadata=meta,
            processing_time=time.time() - start,
        )

    def _process_url(self, url: str, start: float) -> ProcessingResult:
        # Handle arXiv URLs (/abs/... or /pdf/...)
        arxiv_match = re.search(r"arxiv\.org/(?:abs|pdf)/([^\s?#]+)", url, flags=re.IGNORECASE)
        if arxiv_match:
            raw_id = re.sub(r"\.pdf$", "", arxiv_match.group(1).rstrip("/"), flags=re.IGNORECASE)
            meta = self.api.arxiv_lookup(raw_id)
            if not meta:
                meta = PaperMetadata(
                    title=f"arXiv:{raw_id}",
                    arxiv_id=raw_id,
                    oa_status=OAColor.GREEN,
                    oa_url=f"https://arxiv.org/pdf/{raw_id}.pdf",
                    source="arxiv",
                )
            if self.llm_client:
                meta = self._enhance_with_llm(meta)
            return ProcessingResult(
                url=url,
                state=ProcessingState.COMPLETED,
                metadata=meta,
                processing_time=time.time() - start,
            )

        # For other URLs, try to extract a DOI
        doi_match = re.search(r"10\.\d{4,9}/[^\s]+", url)
        if doi_match:
            return self._process_doi(doi_match.group().rstrip(".,;)"), start)

        # Generic URL - record as metadata extracted
        return ProcessingResult(
            url=url,
            state=ProcessingState.METADATA_EXTRACTED,
            metadata=PaperMetadata(title=url),
            processing_time=time.time() - start,
        )

    # ── OA enrichment ─────────────────────────────────────────────────

    def _enrich_oa(self, meta: PaperMetadata) -> PaperMetadata:
        """Try Unpaywall for OA status, fall back to OpenAlex."""
        if not meta.doi:
            return meta
        # Unpaywall (primary)
        if self.config.get("contact_email"):
            data = self.api.unpaywall_check(meta.doi)
            if data:
                oa = ScholarlyAPIClient.unpaywall_oa_info(data)
                meta.oa_status = oa["status"]
                if oa["url"]:
                    meta.oa_url = oa["url"]
                if oa.get("license"):
                    meta.license = oa["license"]
                return meta
        # OpenAlex fallback
        oalex = self.api.openalex_lookup_doi(meta.doi)
        if oalex:
            oalex_meta = ScholarlyAPIClient.openalex_to_metadata(oalex)
            meta.merge_from(oalex_meta)
        return meta

    # ── PDF download ──────────────────────────────────────────────────

    @staticmethod
    def _normalize_pdf_url(url: str) -> str:
        if "arxiv.org/abs/" in url:
            url = url.replace("/abs/", "/pdf/")
            if not url.endswith(".pdf"):
                url = f"{url}.pdf"
        if "mdpi.com" in url and "/pdf" in url:
            url = url.split("?")[0]
            if not url.endswith("/pdf"):
                url = url.rstrip("/") + "/pdf"
        return url

    def _download_pdf_stream(self, url: str, filepath: Path, allow_html_resolve: bool = True) -> bool:
        """Fetch URL, optionally resolve landing-page PDF meta tag, validate %PDF-, and save atomically."""
        headers: Dict[str, str] = {}
        if "mdpi.com" in url or "pmc.ncbi.nlm.nih.gov" in url:
            headers["User-Agent"] = _BROWSER_USER_AGENT

        self.api._throttle(url)
        with self.api.session.get(
            url,
            timeout=self.config["timeout"],
            stream=True,
            allow_redirects=True,
            headers=headers,
        ) as resp:
            if resp.status_code != 200:
                logger.warning("PDF request returned HTTP %d for %s", resp.status_code, url)
                return False

            content_type = (resp.headers.get("content-type") or "").lower()
            final_url = resp.url

            # If we got an HTML landing page, check for citation_pdf_url / alternate PDF link
            if "text/html" in content_type and "pdf" not in content_type:
                if allow_html_resolve:
                    # Read bounded HTML snippet (up to 512 KB) to avoid huge pages
                    html_chunks = []
                    total = 0
                    for chunk in resp.iter_content(8192):
                        if chunk:
                            html_chunks.append(chunk)
                            total += len(chunk)
                            if total >= 512 * 1024:
                                break
                    html_text = b"".join(html_chunks).decode("utf-8", errors="replace")
                    resolved_pdf = _extract_pdf_url_from_html(html_text, final_url)
                    if resolved_pdf and resolved_pdf != url:
                        logger.debug("Resolved landing page %s -> %s", url, resolved_pdf)
                        return self._download_pdf_stream(resolved_pdf, filepath, allow_html_resolve=False)
                logger.warning("Skipping landing page: %s", url)
                return False

            chunk_iter = resp.iter_content(8192)
            first_chunk = b""
            for chunk in chunk_iter:
                if chunk:
                    first_chunk = chunk
                    break

            if not first_chunk or not first_chunk.lstrip().startswith(b"%PDF-"):
                logger.warning(
                    "Response for %s did not contain valid PDF bytes (content-type: %s)",
                    url,
                    content_type,
                )
                return False

            tmp_path = filepath.with_suffix(".pdf.tmp")
            try:
                with open(tmp_path, "wb") as f:
                    f.write(first_chunk)
                    for chunk in chunk_iter:
                        if chunk:
                            f.write(chunk)
                os.replace(tmp_path, filepath)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise
            return True

    def download_pdfs(self, results: List[ProcessingResult]) -> int:
        """Download PDFs for all results that have an OA URL. Returns count available/downloaded."""
        output_dir = Path(self.config["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        self._downloaded_keys = set()
        used_filenames: Set[str] = set()

        for r in results:
            if not r.metadata or not r.metadata.oa_url:
                continue
            key = self._make_key(r.metadata)
            url = self._normalize_pdf_url(r.metadata.oa_url)

            fallback = r.metadata.arxiv_id or r.metadata.doi or "paper"
            stem = _sanitize_filename(r.metadata.title, fallback=fallback)
            filename = f"{stem}.pdf"
            if filename.lower() in used_filenames:
                short_hash = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
                filename = f"{stem}_{short_hash}.pdf"
            used_filenames.add(filename.lower())
            filepath = output_dir / filename

            if filepath.exists() and filepath.stat().st_size > 0:
                count += 1
                self._downloaded_keys.add(key)
                continue

            try:
                if self._download_pdf_stream(url, filepath):
                    logger.info("Downloaded: %s", filepath)
                    count += 1
                    self._downloaded_keys.add(key)
            except Exception as e:
                logger.warning("PDF download failed for %s: %s", url, e)

        return count

    # ── Output ────────────────────────────────────────────────────────

    def save_results(self, results: List[ProcessingResult], filename: Optional[str] = None) -> str:
        output_dir = Path(self.config["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        if not filename:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"results_{ts}.json"
        filepath = output_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in results], f, indent=2, ensure_ascii=False)
        logger.info("Results saved to %s", filepath)
        return str(filepath)

    def generate_report(self, results: List[ProcessingResult]) -> str:
        total = len(results)
        if total == 0:
            return "No results to report."
        completed = sum(1 for r in results if r.state == ProcessingState.COMPLETED)
        failed = sum(1 for r in results if r.state == ProcessingState.FAILED)
        oa_counts: Dict[str, int] = {}
        for r in results:
            if r.metadata and r.metadata.oa_status:
                key = r.metadata.oa_status.value
                oa_counts[key] = oa_counts.get(key, 0) + 1
        journal_counts: Dict[str, int] = {}
        for r in results:
            if r.metadata and r.metadata.journal:
                journal_counts[r.metadata.journal] = journal_counts.get(r.metadata.journal, 0) + 1

        lines = [
            "Academic Paper Search Report",
            "=" * 40,
            f"Total processed: {total}",
            f"Completed:       {completed}",
            f"Failed:          {failed}",
            f"Success rate:    {completed / total * 100:.0f}%",
            "",
            "Open Access Breakdown:",
        ]
        for color, count in sorted(oa_counts.items()):
            lines.append(f"  {color}: {count}")
        if journal_counts:
            lines.append("")
            lines.append("Top Journals:")
            for j, c in sorted(journal_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
                lines.append(f"  {j}: {c}")
        return "\n".join(lines)
