"""API clients for scholarly data sources: Crossref, Unpaywall, OpenAlex, arXiv, CORE, PubMed Central."""

import html
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urlparse
from xml.etree import ElementTree

import requests
import urllib3

from .models import OAColor, PaperMetadata, clean_doi

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

OA_STATUS_MAP: Dict[str, OAColor] = {
    "gold": OAColor.GOLD,
    "green": OAColor.GREEN,
    "hybrid": OAColor.HYBRID,
    "bronze": OAColor.BRONZE,
    "closed": OAColor.CLOSED,
}


def _normalize_whitespace(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned or None


def _reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> Optional[str]:
    """Reconstruct plain-text abstract from OpenAlex's abstract_inverted_index."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return None
    positions: List[tuple[int, str]] = []
    for word, indices in inverted_index.items():
        if not isinstance(indices, list):
            continue
        for idx in indices:
            if isinstance(idx, int):
                positions.append((idx, word))
    if not positions:
        return None
    positions.sort(key=lambda pair: pair[0])
    return _normalize_whitespace(" ".join(word for _, word in positions))


def _format_arxiv_query(query: str) -> str:
    """Format a user query for arXiv's search API using AND semantics for multi-word queries."""
    stripped = query.strip()
    if not stripped:
        return "all:*"
    # Preserve queries that already use arXiv field prefixes or boolean operators
    if re.search(r"\b(all|ti|au|abs|co|jr|cat|rn):", stripped) or re.search(
        r"\b(AND|OR|ANDNOT)\b", stripped
    ):
        return stripped
    # Split respecting quoted phrases
    tokens = re.findall(r'"[^"]+"|\S+', stripped)
    if len(tokens) <= 1:
        return f"all:{stripped}"
    return " AND ".join(f"all:{tok}" for tok in tokens)


class ScholarlyAPIClient:
    """Unified client for Crossref, Unpaywall, OpenAlex, arXiv, CORE, and PubMed Central APIs."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.session = requests.Session()
        ua = config.get("user_agent", "paper-mentat/0.2.0 (research-agent)")
        self.session.headers.update({"User-Agent": ua})
        self.session.verify = config.get("ssl_verify", True)
        if self.session.verify is False:
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        self.email = config.get("contact_email", "")
        self.rate_delay = 1.0 / max(float(config.get("rate_limit_per_second", 1)), 0.1)
        self.timeout = config.get("timeout", 30)
        self.max_retries = max(int(config.get("max_retries", 3)), 0)
        self.backoff_factor = float(config.get("backoff_factor", 0.5))
        self._last_request_by_host: Dict[str, float] = {}
        self._throttle_lock = threading.Lock()

    def _throttle(self, url: str = "") -> None:
        host = urlparse(url).netloc.lower() if url else "_default"
        with self._throttle_lock:
            now = time.monotonic()
            last = self._last_request_by_host.get(host, 0.0)
            elapsed = now - last
            if last > 0.0 and elapsed < self.rate_delay:
                time.sleep(self.rate_delay - elapsed)
            self._last_request_by_host[host] = time.monotonic()

    def _retry_delay(self, attempt: int, resp: Optional[requests.Response] = None) -> float:
        if resp is not None:
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    return min(max(float(retry_after), 0.0), 60.0)
                except ValueError:
                    pass
        return self.backoff_factor * (2**attempt)

    def _get(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Optional[requests.Response]:
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            self._throttle(url)
            try:
                resp = self.session.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=self.timeout,
                )
            except (requests.Timeout, requests.ConnectionError) as e:
                if attempt < self.max_retries:
                    delay = self._retry_delay(attempt)
                    logger.debug(
                        "Transient error for %s (%s); retrying in %.2fs (%d/%d)",
                        url,
                        e,
                        delay,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(delay)
                    continue
                logger.warning("Request failed for %s: %s", url, e)
                return None
            except requests.RequestException as e:
                logger.warning("Request failed for %s: %s", url, e)
                return None

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                delay = self._retry_delay(attempt, resp)
                logger.debug(
                    "HTTP %d for %s; retrying in %.2fs (%d/%d)",
                    resp.status_code,
                    url,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(delay)
                continue

            try:
                resp.raise_for_status()
                return resp
            except requests.HTTPError as e:
                logger.warning("Request failed for %s: %s", url, e)
                return None
        return None

    def _get_json(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Optional[Dict[str, Any]]:
        resp = self._get(url, params=params, headers=headers)
        if not resp:
            return None
        try:
            data = resp.json()
        except ValueError as e:
            logger.warning("Invalid JSON from %s: %s", url, e)
            return None
        if not isinstance(data, dict):
            logger.warning("Unexpected JSON payload type from %s: %s", url, type(data).__name__)
            return None
        return data

    # ── Crossref ──────────────────────────────────────────────────────

    def crossref_search(self, query: str, max_results: int = 20) -> List[Dict[str, Any]]:
        """Search Crossref for works matching a query. Returns list of work items."""
        params: Dict[str, Any] = {"query": query, "rows": max_results, "sort": "relevance"}
        if self.email:
            params["mailto"] = self.email
        data = self._get_json("https://api.crossref.org/works", params)
        if not data:
            return []
        return data.get("message", {}).get("items", [])

    def crossref_lookup_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        """Look up a single DOI via Crossref."""
        cleaned = clean_doi(doi)
        if not cleaned:
            return None
        params = {"mailto": self.email} if self.email else None
        encoded_doi = quote(cleaned, safe="/")
        data = self._get_json(f"https://api.crossref.org/works/{encoded_doi}", params)
        if not data:
            return None
        return data.get("message")

    @staticmethod
    def crossref_to_metadata(item: Dict[str, Any]) -> Optional[PaperMetadata]:
        """Convert a Crossref work item to PaperMetadata, or None for non-article components."""
        doi = clean_doi(item.get("DOI"))
        # Skip non-article types (figures, tables, supplementary components)
        if item.get("type") == "component" or (
            doi and re.search(r"/(fig|table|supp)-\d+", doi, flags=re.IGNORECASE)
        ):
            return None

        title_list = item.get("title", [])
        title = _normalize_whitespace(title_list[0]) if title_list else None
        title = html.unescape(title) if title else "Unknown"

        authors = []
        for a in item.get("author", []):
            name = f"{a.get('given', '')} {a.get('family', '')}".strip()
            if name:
                authors.append(name)

        year = None
        for date_field in ("published-print", "published-online", "issued", "created"):
            parts = item.get(date_field, {}).get("date-parts", [[]])
            if parts and parts[0] and parts[0][0]:
                try:
                    year = int(parts[0][0])
                    break
                except (ValueError, TypeError):
                    pass

        journal_list = item.get("container-title", [])
        journal = html.unescape(journal_list[0]).strip() if journal_list and journal_list[0] else None

        abstract = item.get("abstract", "")
        if abstract:
            abstract = html.unescape(re.sub(r"<[^>]+>", " ", abstract))
            abstract = _normalize_whitespace(abstract)

        return PaperMetadata(
            title=title,
            authors=authors,
            doi=doi,
            publication_year=year,
            journal=journal,
            abstract=abstract or None,
            source="crossref",
        )

    # ── Unpaywall ─────────────────────────────────────────────────────

    def unpaywall_check(self, doi: str) -> Optional[Dict[str, Any]]:
        """Check OA status via Unpaywall. Returns the raw API response dict."""
        if not self.email:
            logger.warning("Unpaywall requires contact_email in config")
            return None
        cleaned = clean_doi(doi)
        if not cleaned:
            return None
        encoded_doi = quote(cleaned, safe="/")
        return self._get_json(f"https://api.unpaywall.org/v2/{encoded_doi}", {"email": self.email})

    @staticmethod
    def unpaywall_oa_info(data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract OA color, best PDF/landing URL, and license from Unpaywall response."""
        is_oa = data.get("is_oa", False)
        if not is_oa:
            return {"status": OAColor.CLOSED, "url": None, "license": None}

        oa_color = OA_STATUS_MAP.get((data.get("oa_status") or "").lower(), OAColor.UNKNOWN)
        best = data.get("best_oa_location") or {}
        pdf_url = best.get("url_for_pdf")
        if not pdf_url:
            for loc in data.get("oa_locations") or []:
                if isinstance(loc, dict) and loc.get("url_for_pdf"):
                    pdf_url = loc["url_for_pdf"]
                    break
        return {
            "status": oa_color,
            "url": pdf_url or best.get("url"),
            "license": best.get("license"),
        }

    # ── OpenAlex ──────────────────────────────────────────────────────

    def openalex_search(self, query: str, max_results: int = 20) -> List[Dict[str, Any]]:
        """Search OpenAlex for works."""
        params: Dict[str, Any] = {"search": query, "per_page": min(max_results, 200)}
        if self.email:
            params["mailto"] = self.email
        data = self._get_json("https://api.openalex.org/works", params)
        if not data:
            return []
        return data.get("results", [])

    def openalex_lookup_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        """Look up a DOI via OpenAlex."""
        cleaned = clean_doi(doi)
        if not cleaned:
            return None
        params = {"mailto": self.email} if self.email else None
        encoded_doi = quote(cleaned, safe="/")
        return self._get_json(f"https://api.openalex.org/works/doi:{encoded_doi}", params)

    @staticmethod
    def openalex_to_metadata(item: Dict[str, Any]) -> PaperMetadata:
        """Convert an OpenAlex work to PaperMetadata."""
        title = _normalize_whitespace(item.get("title")) or "Unknown"
        authors = []
        for authorship in item.get("authorships", []):
            name = (authorship.get("author") or {}).get("display_name")
            if name:
                authors.append(name)

        year = item.get("publication_year")
        primary = item.get("primary_location") or {}
        source = primary.get("source") or {}
        journal = source.get("display_name")
        doi = clean_doi(item.get("doi"))

        oa = item.get("open_access") or {}
        best_oa = item.get("best_oa_location") or {}
        oa_url = best_oa.get("pdf_url") or oa.get("oa_url") or best_oa.get("landing_page_url")
        oa_status: Optional[OAColor] = None
        raw_status = (oa.get("oa_status") or "").lower()
        if raw_status in OA_STATUS_MAP:
            oa_status = OA_STATUS_MAP[raw_status]
        elif oa.get("is_oa"):
            oa_status = OAColor.GREEN
        elif "is_oa" in oa:
            oa_status = OAColor.CLOSED

        license_val = best_oa.get("license") or primary.get("license")
        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))

        return PaperMetadata(
            title=title,
            authors=authors,
            doi=doi,
            publication_year=year,
            journal=journal,
            abstract=abstract,
            oa_status=oa_status,
            oa_url=oa_url,
            license=license_val,
            source="openalex",
        )

    # ── arXiv ─────────────────────────────────────────────────────────

    @staticmethod
    def _parse_arxiv_entries(xml_bytes: bytes) -> List[PaperMetadata]:
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }
        try:
            root = ElementTree.fromstring(xml_bytes)
        except ElementTree.ParseError:
            logger.warning("Failed to parse arXiv XML response")
            return []

        results: List[PaperMetadata] = []
        for entry in root.findall("atom:entry", ns):
            title_el = entry.find("atom:title", ns)
            title = _normalize_whitespace(title_el.text if title_el is not None else None) or "Unknown"
            authors = []
            for author_el in entry.findall("atom:author", ns):
                name_el = author_el.find("atom:name", ns)
                if name_el is not None and name_el.text:
                    authors.append(name_el.text.strip())
            summary_el = entry.find("atom:summary", ns)
            abstract = _normalize_whitespace(summary_el.text if summary_el is not None else None)

            id_el = entry.find("atom:id", ns)
            arxiv_url = id_el.text.strip() if id_el is not None and id_el.text else ""
            arxiv_id = None
            m = re.search(r"arxiv\.org/abs/(.+)", arxiv_url)
            if m:
                arxiv_id = m.group(1).strip()

            doi_el = entry.find("arxiv:doi", ns)
            doi = clean_doi(doi_el.text) if doi_el is not None and doi_el.text else None

            published_el = entry.find("atom:published", ns)
            year = None
            if published_el is not None and published_el.text:
                try:
                    year = int(published_el.text[:4])
                except (ValueError, TypeError):
                    pass

            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None
            results.append(
                PaperMetadata(
                    title=title,
                    authors=authors,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    publication_year=year,
                    abstract=abstract,
                    oa_status=OAColor.GREEN,
                    oa_url=pdf_url,
                    source="arxiv",
                )
            )
        return results

    def arxiv_search(self, query: str, max_results: int = 20) -> List[PaperMetadata]:
        """Search arXiv and return parsed metadata."""
        params = {
            "search_query": _format_arxiv_query(query),
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        resp = self._get("https://export.arxiv.org/api/query", params)
        if not resp:
            return []
        return self._parse_arxiv_entries(resp.content)

    def arxiv_lookup(self, arxiv_id: str) -> Optional[PaperMetadata]:
        """Fetch metadata for a single arXiv ID."""
        cleaned = re.sub(r"^arxiv:\s*", "", arxiv_id.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r"\.pdf$", "", cleaned, flags=re.IGNORECASE)
        if not cleaned:
            return None
        resp = self._get("https://export.arxiv.org/api/query", {"id_list": cleaned})
        if not resp:
            return None
        entries = self._parse_arxiv_entries(resp.content)
        return entries[0] if entries else None

    # ── CORE.ac.uk ─────────────────────────────────────────────────────

    def core_search(self, query: str, max_results: int = 20) -> List[PaperMetadata]:
        """Search CORE.ac.uk full text index. Requires core_api_key in config."""
        api_key = self.config.get("core_api_key")
        if not api_key:
            logger.info("core_api_key not set in config, skipping CORE search")
            return []
        # Wrap multi-word queries in quotes with proximity slop for phrase-like matching
        core_query = query
        if " " in core_query and not (core_query.startswith('"') or ":" in core_query):
            core_query = f'"{core_query}"~10'
        params: Dict[str, Any] = {"q": core_query, "limit": min(max_results, 100), "sort": "relevance"}
        data = self._get_json(
            "https://api.core.ac.uk/v3/search/works",
            params=params,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        if not data:
            return []

        results: List[PaperMetadata] = []
        for item in data.get("results", []):
            dl_url = item.get("downloadUrl") or item.get("sourceFulltextUrls")
            if isinstance(dl_url, list):
                dl_url = next((u for u in dl_url if u), None)
            authors = [
                a.get("name", "").strip()
                for a in item.get("authors", [])
                if isinstance(a, dict) and a.get("name", "").strip()
            ]
            results.append(
                PaperMetadata(
                    title=_normalize_whitespace(item.get("title")) or "Unknown",
                    authors=authors,
                    doi=clean_doi(item.get("doi")),
                    publication_year=item.get("yearPublished"),
                    journal=item.get("publisher"),
                    abstract=_normalize_whitespace(item.get("abstract")),
                    oa_status=OAColor.GREEN if dl_url else None,
                    oa_url=dl_url,
                    source="core",
                )
            )
        return results

    # ── PubMed Central ────────────────────────────────────────────────

    def _pmc_search_ids(self, query: str, max_results: int = 20) -> List[str]:
        params: Dict[str, Any] = {
            "db": "pmc",
            "term": f"{query} open access[filter]",
            "retmax": max_results,
            "retmode": "json",
        }
        if self.email:
            params["email"] = self.email
        data = self._get_json("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", params)
        if not data:
            return []
        return data.get("esearchresult", {}).get("idlist", [])

    def pmc_search(self, query: str, max_results: int = 20) -> List[str]:
        """Search PubMed Central, return list of PMC article URLs."""
        ids = self._pmc_search_ids(query, max_results)
        return [f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmcid}/" for pmcid in ids]

    def pmc_search_metadata(self, query: str, max_results: int = 20) -> List[PaperMetadata]:
        """Search PubMed Central open-access subset and return parsed PaperMetadata."""
        ids = self._pmc_search_ids(query, max_results)
        if not ids:
            return []

        params: Dict[str, Any] = {
            "db": "pmc",
            "id": ",".join(ids),
            "retmode": "json",
        }
        if self.email:
            params["email"] = self.email
        summary_data = self._get_json("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi", params)
        if not summary_data:
            return []

        result_map = summary_data.get("result") or {}
        results: List[PaperMetadata] = []
        for pmcid in ids:
            rec = result_map.get(str(pmcid))
            if not isinstance(rec, dict):
                continue
            title = _normalize_whitespace(rec.get("title")) or f"PMC{pmcid}"
            authors = [
                a.get("name", "").strip()
                for a in rec.get("authors", [])
                if isinstance(a, dict) and a.get("name", "").strip()
            ]
            doi = None
            for aid in rec.get("articleids", []):
                if isinstance(aid, dict) and aid.get("idtype") == "doi":
                    doi = clean_doi(aid.get("value"))
                    break
            year = None
            pubdate = rec.get("pubdate") or rec.get("epubdate") or ""
            year_match = re.search(r"\b(19|20)\d{2}\b", str(pubdate))
            if year_match:
                year = int(year_match.group())
            journal = rec.get("fulljournalname") or rec.get("source")
            pdf_url = f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmcid}/pdf/"
            results.append(
                PaperMetadata(
                    title=title,
                    authors=authors,
                    doi=doi,
                    publication_year=year,
                    journal=journal,
                    oa_status=OAColor.GREEN,
                    oa_url=pdf_url,
                    source="pmc",
                )
            )
        return results
