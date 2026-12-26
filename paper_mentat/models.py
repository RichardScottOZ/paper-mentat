"""Data models for the academic paper framework."""

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


def clean_doi(doi: Optional[str]) -> Optional[str]:
    """Strip common DOI URL/label prefixes and surrounding whitespace."""
    if not doi:
        return None
    cleaned = doi.strip()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip().rstrip(".,;)")
    return cleaned or None


def normalize_doi(doi: Optional[str]) -> Optional[str]:
    """Return a canonical lowercase DOI for deduplication."""
    cleaned = clean_doi(doi)
    return cleaned.lower() if cleaned else None


def normalize_arxiv_id(arxiv_id: Optional[str]) -> Optional[str]:
    """Return a canonical version-stripped arXiv ID for deduplication."""
    if not arxiv_id:
        return None
    cleaned = arxiv_id.strip()
    cleaned = re.sub(r"^arxiv:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\.pdf$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"v\d+$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.lower() or None


def normalize_title(title: Optional[str]) -> str:
    """Return a normalized alphanumeric lowercase title for deduplication."""
    if not title:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", title.lower())).strip()


class ProcessingState(Enum):
    NEW = "new"
    TRIAGED = "triaged"
    METADATA_EXTRACTED = "metadata_extracted"
    OA_VERIFIED = "oa_verified"
    COMPLETED = "completed"
    FAILED = "failed"


class OAColor(Enum):
    GOLD = "gold"
    GREEN = "green"
    HYBRID = "hybrid"
    BRONZE = "bronze"
    CLOSED = "closed"
    UNKNOWN = "unknown"


@dataclass
class PaperMetadata:
    title: str
    authors: List[str] = field(default_factory=list)
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    publication_year: Optional[int] = None
    journal: Optional[str] = None
    abstract: Optional[str] = None
    keywords: List[str] = field(default_factory=list)
    oa_status: Optional[OAColor] = None
    oa_url: Optional[str] = None
    license: Optional[str] = None
    source: Optional[str] = None

    def merge_from(self, other: "PaperMetadata") -> None:
        """Merge missing or richer metadata fields from another record in place."""
        if (not self.title or self.title == "Unknown") and other.title and other.title != "Unknown":
            self.title = other.title
        if not self.authors and other.authors:
            self.authors = list(other.authors)
        if not self.doi and other.doi:
            self.doi = other.doi
        if not self.arxiv_id and other.arxiv_id:
            self.arxiv_id = other.arxiv_id
        if self.publication_year is None and other.publication_year is not None:
            self.publication_year = other.publication_year
        if not self.journal and other.journal:
            self.journal = other.journal
        if not self.abstract and other.abstract:
            self.abstract = other.abstract
        if other.keywords:
            existing = {k.lower() for k in self.keywords}
            for kw in other.keywords:
                if kw and kw.lower() not in existing:
                    self.keywords.append(kw)
                    existing.add(kw.lower())
        if not self.license and other.license:
            self.license = other.license
        if not self.source and other.source:
            self.source = other.source

        # Prefer known OA status and direct OA URL when missing
        if not self.oa_url and other.oa_url:
            self.oa_url = other.oa_url
            if other.oa_status and other.oa_status != OAColor.UNKNOWN:
                self.oa_status = other.oa_status
        elif (self.oa_status is None or self.oa_status == OAColor.UNKNOWN) and other.oa_status:
            self.oa_status = other.oa_status

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.oa_status:
            d["oa_status"] = self.oa_status.value
        return d


@dataclass
class ProcessingResult:
    url: str
    state: ProcessingState = ProcessingState.NEW
    metadata: Optional[PaperMetadata] = None
    error_message: Optional[str] = None
    processing_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "url": self.url,
            "state": self.state.value,
            "processing_time": self.processing_time,
            "error_message": self.error_message,
        }
        if self.metadata:
            d["metadata"] = self.metadata.to_dict()
        return d
