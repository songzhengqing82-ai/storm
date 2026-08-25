"""Academic literature retrieval for STORM.

This module combines results from the public arXiv API and the Semantic Scholar
Academic Graph API, then converts them to the dictionary shape expected by
``knowledge_storm.interface.Retriever``.
"""

import copy
import logging
import math
import os
import re
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Dict, List, Optional, Union

import dspy
import requests


logger = logging.getLogger(__name__)


class AcademicRetriever(dspy.Retrieve):
    """Retrieve and rank academic papers from arXiv and Semantic Scholar."""

    ARXIV_API_URL = "https://export.arxiv.org/api/query"
    SEMANTIC_SCHOLAR_API_URL = (
        "https://api.semanticscholar.org/graph/v1/paper/search"
    )
    SEMANTIC_SCHOLAR_FIELDS = (
        "title,abstract,authors,year,citationCount,url,publicationDate,"
        "openAccessPdf,externalIds"
    )
    USER_AGENT = "knowledge-storm-academic-retriever/1.0"
    ARXIV_SOURCE = "arXiv"
    SEMANTIC_SCHOLAR_SOURCE = "Semantic Scholar"

    _ATOM_NAMESPACE = "http://www.w3.org/2005/Atom"
    _TOKEN_PATTERN = re.compile(r"[\w]+", flags=re.UNICODE)
    _QUERY_PREFIX_PATTERN = re.compile(
        r"^\s*(?:[-*]\s*)?(?:search\s+query|query)\s*\d*\s*[:.)-]\s*",
        flags=re.IGNORECASE,
    )
    _RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}

    def __init__(
        self,
        semantic_scholar_api_key: Optional[str] = None,
        k: int = 3,
        candidate_multiplier: int = 3,
        timeout: float = 30.0,
        max_retries: int = 2,
        backoff_factor: float = 1.0,
        arxiv_min_interval: float = 3.0,
        semantic_scholar_min_interval: float = 1.0,
        http_client=None,
        sleep_func=None,
        monotonic_func=None,
    ):
        """Initialize the academic retriever.

        Args:
            semantic_scholar_api_key: Optional Semantic Scholar API key. When it
                is omitted, ``SEMANTIC_SCHOLAR_API_KEY`` is read from the
                environment. Semantic Scholar also permits unauthenticated
                requests, subject to its public rate limits.
            k: Number of ranked papers returned for each query.
            candidate_multiplier: Number of candidates fetched from each source
                relative to ``k`` before deduplication and ranking.
            timeout: HTTP request timeout in seconds.
            max_retries: Number of retries after a transient HTTP/network error.
            backoff_factor: Base delay for exponential retry backoff.
            arxiv_min_interval: Minimum seconds between arXiv requests. arXiv
                asks API clients to wait three seconds between consecutive calls.
            semantic_scholar_min_interval: Minimum seconds between Semantic
                Scholar requests. A standard API key permits one request/second.
            http_client: Optional requests-compatible client, primarily useful
                for tests.
            sleep_func: Optional replacement for ``time.sleep`` in tests.
            monotonic_func: Optional replacement for ``time.monotonic`` in tests.
        """
        if k <= 0:
            raise ValueError("k must be greater than zero")
        if candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be greater than zero")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if backoff_factor < 0:
            raise ValueError("backoff_factor cannot be negative")
        if arxiv_min_interval < 0 or semantic_scholar_min_interval < 0:
            raise ValueError("request intervals cannot be negative")

        super().__init__(k=k)
        self.k = k
        self.candidate_multiplier = candidate_multiplier
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.http_client = http_client or requests
        self._sleep = sleep_func or time.sleep
        self._monotonic = monotonic_func or time.monotonic
        self.semantic_scholar_api_key = semantic_scholar_api_key or os.getenv(
            "SEMANTIC_SCHOLAR_API_KEY"
        )
        self.usage = 0
        self._usage_lock = threading.Lock()
        self._cache = {}
        self._cache_locks = {}
        self._cache_guard = threading.Lock()
        self._source_min_intervals = {
            self.ARXIV_SOURCE: float(arxiv_min_interval),
            self.SEMANTIC_SCHOLAR_SOURCE: float(
                semantic_scholar_min_interval
            ),
        }
        self._source_request_locks = {
            source: threading.Lock() for source in self._source_min_intervals
        }
        self._last_request_started = {
            source: None for source in self._source_min_intervals
        }

    def get_usage_and_reset(self) -> Dict[str, int]:
        """Return the number of academic queries issued since the last reset."""
        with self._usage_lock:
            usage = self.usage
            self.usage = 0
        return {"AcademicRetriever": usage}

    def retrieve(self, query: str, exclude_urls: Optional[List[str]] = None):
        """Convenience API for callers outside STORM's DSPy adapter."""
        return self.forward(query, exclude_urls=exclude_urls)

    def forward(
        self,
        query_or_queries: Union[str, List[str]],
        exclude_urls: Optional[List[str]] = None,
    ) -> List[dict]:
        """Retrieve the top academic papers for one or more search queries.

        Results include STORM's required ``description``, ``snippets``,
        ``title``, ``url``, and ``meta`` fields. The ``content``, ``source``,
        and ``metadata`` aliases mirror the user-facing academic document
        schema and are ignored safely by STORM's existing adapter.
        """
        queries = (
            [query_or_queries]
            if isinstance(query_or_queries, str)
            else list(query_or_queries)
        )
        excluded = set(exclude_urls or [])
        with self._usage_lock:
            self.usage += len(queries)
        collected_results = []

        for query in queries:
            query = self._clean_query(query)
            if not query:
                continue

            candidate_count = min(
                100, max(self.k, self.k * self.candidate_multiplier)
            )
            arxiv_results = self._retrieve_source_cached(
                source=self.ARXIV_SOURCE,
                query=query,
                limit=candidate_count,
                retrieve=lambda: self._search_arxiv(query, candidate_count),
            )
            semantic_scholar_results = self._retrieve_source_cached(
                source=self.SEMANTIC_SCHOLAR_SOURCE,
                query=query,
                limit=candidate_count,
                retrieve=lambda: self._search_semantic_scholar(
                    query, candidate_count
                ),
            )

            candidates = [
                document
                for document in arxiv_results + semantic_scholar_results
                if document.get("url") not in excluded
            ]
            candidates = self._deduplicate(candidates)
            ranked_results = self._rank(query, candidates)[: self.k]

            for document in ranked_results:
                self._add_compatibility_aliases(document)
            collected_results.extend(ranked_results)

        return collected_results

    def _retrieve_source_cached(
        self, source: str, query: str, limit: int, retrieve
    ) -> List[dict]:
        """Return a process-local cached result without duplicating in-flight calls."""
        cache_key = (source, query.casefold(), limit)
        with self._cache_guard:
            cache_lock = self._cache_locks.setdefault(
                cache_key, threading.Lock()
            )

        with cache_lock:
            with self._cache_guard:
                cached = self._cache.get(cache_key)
            if cached is not None:
                return copy.deepcopy(cached)

            results = self._retrieve_source_safely(source, query, retrieve)
            if results:
                with self._cache_guard:
                    self._cache[cache_key] = copy.deepcopy(results)
            return results

    def _retrieve_source_safely(self, source: str, query: str, retrieve):
        try:
            return retrieve()
        except Exception as exc:
            logger.warning(
                "%s retrieval failed for query %r: %s", source, query, exc
            )
            return []

    def _get_with_retry(self, source: str, url: str, **kwargs):
        """Issue a rate-limited GET and retry transient failures with backoff."""
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            response = None
            try:
                self._wait_for_request_slot(source)
                response = self.http_client.get(url, **kwargs)
                response.raise_for_status()
                return response
            except Exception as exc:
                if attempt >= self.max_retries or not self._is_retryable(
                    exc, response
                ):
                    raise

                delay = self._retry_delay(attempt, response)
                logger.warning(
                    "%s request attempt %d/%d failed: %s; retrying in %.1fs",
                    source,
                    attempt + 1,
                    attempts,
                    exc,
                    delay,
                )
                self._sleep(delay)

        raise RuntimeError(f"{source} request exhausted retries")

    def _wait_for_request_slot(self, source: str) -> None:
        interval = self._source_min_intervals[source]
        lock = self._source_request_locks[source]
        with lock:
            now = self._monotonic()
            last_started = self._last_request_started[source]
            if last_started is not None:
                remaining = interval - (now - last_started)
                if remaining > 0:
                    self._sleep(remaining)
            self._last_request_started[source] = self._monotonic()

    def _retry_delay(self, attempt: int, response) -> float:
        retry_after = 0.0
        headers = getattr(response, "headers", {}) or {}
        try:
            retry_after = max(0.0, float(headers.get("Retry-After", 0)))
        except (TypeError, ValueError):
            retry_after = 0.0
        exponential_delay = self.backoff_factor * (2**attempt)
        return min(30.0, max(retry_after, exponential_delay))

    @classmethod
    def _is_retryable(cls, exc: Exception, response) -> bool:
        status_code = getattr(response, "status_code", None)
        if status_code is None:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code is None:
            return True
        return status_code in cls._RETRYABLE_STATUS_CODES

    def _search_arxiv(self, query: str, limit: int) -> List[dict]:
        response = self._get_with_retry(
            self.ARXIV_SOURCE,
            self.ARXIV_API_URL,
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": limit,
                "sortBy": "relevance",
                "sortOrder": "descending",
            },
            headers={"User-Agent": self.USER_AGENT},
            timeout=self.timeout,
        )
        response.raise_for_status()
        root = ET.fromstring(response.content)
        namespace = {"atom": self._ATOM_NAMESPACE}
        results = []

        for source_rank, entry in enumerate(root.findall("atom:entry", namespace)):
            title = self._clean_text(entry.findtext("atom:title", "", namespace))
            abstract = self._clean_text(
                entry.findtext("atom:summary", "", namespace)
            )
            published_date = self._clean_text(
                entry.findtext("atom:published", "", namespace)
            )
            authors = [
                self._clean_text(author.findtext("atom:name", "", namespace))
                for author in entry.findall("atom:author", namespace)
            ]
            authors = [author for author in authors if author]

            entry_id = self._clean_text(entry.findtext("atom:id", "", namespace))
            url = ""
            pdf_url = ""
            for link in entry.findall("atom:link", namespace):
                href = link.attrib.get("href", "")
                if link.attrib.get("rel") == "alternate" and not url:
                    url = href
                if link.attrib.get("title") == "pdf":
                    pdf_url = href
            url = self._https_url(url or entry_id)
            pdf_url = self._https_url(pdf_url)
            paper_id = self._arxiv_id(entry_id or url)
            year = self._year_from_date(published_date)

            if not title or not abstract or not url:
                continue

            results.append(
                self._document(
                    title=title,
                    abstract=abstract,
                    url=url,
                    source="arxiv",
                    authors=authors,
                    year=year,
                    citation_count=0,
                    paper_id=paper_id,
                    published_date=published_date,
                    pdf_url=pdf_url,
                    source_rank=source_rank,
                    extra_metadata={"arxiv_id": paper_id},
                )
            )

        return results

    def _search_semantic_scholar(self, query: str, limit: int) -> List[dict]:
        headers = {"User-Agent": self.USER_AGENT}
        if self.semantic_scholar_api_key:
            headers["x-api-key"] = self.semantic_scholar_api_key

        response = self._get_with_retry(
            self.SEMANTIC_SCHOLAR_SOURCE,
            self.SEMANTIC_SCHOLAR_API_URL,
            params={
                "query": query.replace("-", " "),
                "limit": limit,
                "fields": self.SEMANTIC_SCHOLAR_FIELDS,
            },
            headers=headers,
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Semantic Scholar returned a non-object response")
        results = []

        for source_rank, paper in enumerate(payload.get("data") or []):
            if not isinstance(paper, dict):
                continue
            title = self._clean_text(paper.get("title", ""))
            abstract = self._clean_text(paper.get("abstract", ""))
            paper_id = self._clean_text(paper.get("paperId", ""))
            url = self._https_url(paper.get("url", ""))
            if not url and paper_id:
                url = f"https://www.semanticscholar.org/paper/{paper_id}"

            authors = [
                self._clean_text(author.get("name", ""))
                for author in (paper.get("authors") or [])
                if isinstance(author, dict)
            ]
            authors = [author for author in authors if author]
            open_access_pdf = paper.get("openAccessPdf") or {}
            if not isinstance(open_access_pdf, dict):
                open_access_pdf = {}
            pdf_url = self._https_url(open_access_pdf.get("url", ""))
            external_ids = paper.get("externalIds") or {}
            if not isinstance(external_ids, dict):
                external_ids = {}

            if not title or not abstract or not url:
                continue

            results.append(
                self._document(
                    title=title,
                    abstract=abstract,
                    url=url,
                    source="semantic_scholar",
                    authors=authors,
                    year=self._coerce_int(paper.get("year")),
                    citation_count=self._coerce_int(paper.get("citationCount")),
                    paper_id=paper_id,
                    published_date=self._clean_text(
                        paper.get("publicationDate", "")
                    ),
                    pdf_url=pdf_url,
                    source_rank=source_rank,
                    extra_metadata={
                        "semantic_scholar_paper_id": paper_id,
                        "external_ids": external_ids,
                    },
                )
            )

        return results

    @staticmethod
    def _document(
        title: str,
        abstract: str,
        url: str,
        source: str,
        authors: List[str],
        year: int,
        citation_count: int,
        paper_id: str,
        published_date: str,
        pdf_url: str,
        source_rank: int,
        extra_metadata: Optional[dict] = None,
    ) -> dict:
        metadata = {
            "source": source,
            "sources": [source],
            "authors": authors,
            "year": year,
            "citation_count": citation_count,
            "paper_id": paper_id,
            "published_date": published_date,
            "pdf_url": pdf_url,
            "source_rank": source_rank,
            "source_urls": {source: url},
        }
        metadata.update(extra_metadata or {})
        return {
            "title": title,
            "description": abstract,
            "snippets": [abstract],
            "url": url,
            "meta": metadata,
        }

    def _deduplicate(self, documents: List[dict]) -> List[dict]:
        deduplicated = {}
        for document in documents:
            key = self._normalise_title(document.get("title", ""))
            key = key or document.get("url", "")
            if key in deduplicated:
                self._merge_document(deduplicated[key], document)
            else:
                deduplicated[key] = document
        return list(deduplicated.values())

    def _merge_document(self, existing: dict, incoming: dict) -> None:
        existing_meta = existing["meta"]
        incoming_meta = incoming["meta"]
        existing_sources = existing_meta.get("sources", [])
        for source in incoming_meta.get("sources", []):
            if source not in existing_sources:
                existing_sources.append(source)
        existing_meta["sources"] = existing_sources
        existing_meta["source"] = "+".join(existing_sources)
        existing_meta["source_urls"].update(incoming_meta.get("source_urls", {}))

        existing_authors = existing_meta.get("authors", [])
        for author in incoming_meta.get("authors", []):
            if author not in existing_authors:
                existing_authors.append(author)
        existing_meta["authors"] = existing_authors
        existing_meta["citation_count"] = max(
            self._coerce_int(existing_meta.get("citation_count")),
            self._coerce_int(incoming_meta.get("citation_count")),
        )
        existing_meta["year"] = max(
            self._coerce_int(existing_meta.get("year")),
            self._coerce_int(incoming_meta.get("year")),
        )
        existing_meta["source_rank"] = min(
            self._coerce_int(existing_meta.get("source_rank")),
            self._coerce_int(incoming_meta.get("source_rank")),
        )

        for key in (
            "semantic_scholar_paper_id",
            "arxiv_id",
            "external_ids",
            "published_date",
            "pdf_url",
        ):
            if incoming_meta.get(key) and not existing_meta.get(key):
                existing_meta[key] = incoming_meta[key]

        semantic_scholar_id = incoming_meta.get("semantic_scholar_paper_id")
        if semantic_scholar_id:
            existing_meta["paper_id"] = semantic_scholar_id

        if len(incoming.get("description", "")) > len(
            existing.get("description", "")
        ):
            existing["description"] = incoming["description"]
            existing["snippets"] = list(incoming["snippets"])

    def _rank(self, query: str, documents: List[dict]) -> List[dict]:
        if not documents:
            return []

        max_log_citations = max(
            math.log1p(self._coerce_int(document["meta"].get("citation_count")))
            for document in documents
        )
        current_year = datetime.now(timezone.utc).year

        for document in documents:
            relevance = self._relevance_score(query, document)
            citation_count = self._coerce_int(
                document["meta"].get("citation_count")
            )
            citation_score = (
                math.log1p(citation_count) / max_log_citations
                if max_log_citations > 0
                else 0.0
            )
            year = self._coerce_int(document["meta"].get("year"))
            recency_score = (
                max(0.0, min(1.0, 1.0 - ((current_year - year) / 20.0)))
                if year
                else 0.0
            )
            ranking_score = (
                0.60 * relevance + 0.25 * citation_score + 0.15 * recency_score
            )
            document["meta"].update(
                {
                    "relevance_score": round(relevance, 6),
                    "citation_score": round(citation_score, 6),
                    "recency_score": round(recency_score, 6),
                    "ranking_score": round(ranking_score, 6),
                }
            )

        return sorted(
            documents,
            key=lambda document: (
                document["meta"]["ranking_score"],
                self._coerce_int(document["meta"].get("citation_count")),
                self._coerce_int(document["meta"].get("year")),
            ),
            reverse=True,
        )

    def _relevance_score(self, query: str, document: dict) -> float:
        query_tokens = set(self._tokens(query))
        if not query_tokens:
            return 0.0

        title_tokens = set(self._tokens(document.get("title", "")))
        abstract_tokens = set(self._tokens(document.get("description", "")))
        title_overlap = len(query_tokens & title_tokens) / len(query_tokens)
        abstract_overlap = len(query_tokens & abstract_tokens) / len(query_tokens)
        source_rank = self._coerce_int(document["meta"].get("source_rank"))
        api_rank_score = 1.0 / (source_rank + 1)
        return min(
            1.0, 0.65 * title_overlap + 0.25 * abstract_overlap + 0.10 * api_rank_score
        )

    @classmethod
    def _tokens(cls, text: str) -> List[str]:
        return [token.casefold() for token in cls._TOKEN_PATTERN.findall(text or "")]

    @staticmethod
    def _normalise_title(title: str) -> str:
        normalized = unicodedata.normalize("NFKC", title or "").casefold()
        return re.sub(r"[\W_]+", "", normalized, flags=re.UNICODE)

    @staticmethod
    def _clean_text(value) -> str:
        if value is None:
            return ""
        return " ".join(str(value).split())

    @classmethod
    def _clean_query(cls, value) -> str:
        query = cls._clean_text(value)
        query = cls._QUERY_PREFIX_PATTERN.sub("", query, count=1).strip()
        quote_pairs = {'"': '"', "'": "'", "“": "”", "‘": "’"}
        if len(query) >= 2 and quote_pairs.get(query[0]) == query[-1]:
            query = query[1:-1].strip()
        return query

    @staticmethod
    def _https_url(url: str) -> str:
        url = str(url or "").strip()
        if url.startswith("http://"):
            return "https://" + url[len("http://") :]
        return url

    @staticmethod
    def _arxiv_id(url: str) -> str:
        value = str(url or "").rstrip("/").split("/")[-1]
        return re.sub(r"v\d+$", "", value)

    @classmethod
    def _year_from_date(cls, value: str) -> int:
        match = re.match(r"^(\d{4})", value or "")
        return cls._coerce_int(match.group(1)) if match else 0

    @staticmethod
    def _coerce_int(value) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _add_compatibility_aliases(document: dict) -> None:
        document["content"] = (
            document.get("snippets", [""])[0] if document.get("snippets") else ""
        )
        document["source"] = document.get("meta", {}).get("source", "")
        document["metadata"] = dict(document.get("meta", {}))
