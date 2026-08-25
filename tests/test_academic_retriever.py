import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock


try:
    import dspy  # noqa: F401
except ModuleNotFoundError:
    dspy_stub = types.ModuleType("dspy")

    class Retrieve:
        def __init__(self, k=3):
            self.k = k

    dspy_stub.Retrieve = Retrieve
    sys.modules["dspy"] = dspy_stub

try:
    import requests
except ModuleNotFoundError:
    requests = types.ModuleType("requests")

    class RequestException(Exception):
        pass

    requests.RequestException = RequestException
    sys.modules["requests"] = requests


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "knowledge_storm" / "academic_retriever.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "academic_retriever_under_test", MODULE_PATH
)
ACADEMIC_RETRIEVER_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(ACADEMIC_RETRIEVER_MODULE)
AcademicRetriever = ACADEMIC_RETRIEVER_MODULE.AcademicRetriever


ARXIV_RESPONSE = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v2</id>
    <published>2024-01-02T00:00:00Z</published>
    <title>Large Language Model Agents: A Survey</title>
    <summary>A short survey of autonomous large language model agents.</summary>
    <author><name>Alice Researcher</name></author>
    <author><name>Bob Scientist</name></author>
    <link href="http://arxiv.org/abs/2401.00001v2" rel="alternate" type="text/html" />
    <link title="pdf" href="http://arxiv.org/pdf/2401.00001v2"
          rel="related" type="application/pdf" />
  </entry>
</feed>
"""


SEMANTIC_SCHOLAR_RESPONSE = {
    "total": 1,
    "data": [
        {
            "paperId": "semantic-paper-id",
            "title": "Large Language Model Agents: A Survey",
            "abstract": (
                "A comprehensive survey of autonomous large language model agents, "
                "their architectures, applications, and evaluation methods."
            ),
            "authors": [
                {"authorId": "1", "name": "Alice Researcher"},
                {"authorId": "2", "name": "Bob Scientist"},
            ],
            "year": 2024,
            "citationCount": 125,
            "url": "https://www.semanticscholar.org/paper/semantic-paper-id",
            "publicationDate": "2024-01-02",
            "openAccessPdf": {"url": "https://example.org/paper.pdf"},
            "externalIds": {"ArXiv": "2401.00001"},
        }
    ],
}


class FakeResponse:
    def __init__(
        self, content=b"", payload=None, error=None, status_code=200, headers=None
    ):
        self.content = content
        self._payload = payload
        self._error = error
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self):
        if self._error:
            raise self._error

    def json(self):
        return self._payload


class AcademicRetrieverTests(unittest.TestCase):
    def _client(self):
        client = Mock()

        def get(url, **kwargs):
            if "arxiv.org" in url:
                return FakeResponse(content=ARXIV_RESPONSE)
            return FakeResponse(payload=SEMANTIC_SCHOLAR_RESPONSE)

        client.get.side_effect = get
        return client

    def test_combines_sources_and_returns_storm_compatible_documents(self):
        client = self._client()
        retriever = AcademicRetriever(
            semantic_scholar_api_key="test-key", k=1, http_client=client
        )

        results = retriever.forward("Large Language Model Agents")

        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result["title"], "Large Language Model Agents: A Survey")
        self.assertEqual(result["meta"]["citation_count"], 125)
        self.assertEqual(result["meta"]["paper_id"], "semantic-paper-id")
        self.assertEqual(result["meta"]["arxiv_id"], "2401.00001")
        self.assertEqual(
            result["meta"]["source"], "arxiv+semantic_scholar"
        )
        self.assertEqual(result["content"], result["snippets"][0])
        self.assertEqual(result["source"], result["meta"]["source"])
        self.assertEqual(result["metadata"], result["meta"])
        self.assertTrue(result["meta"]["pdf_url"].startswith("https://"))

        self.assertTrue(
            {"url", "title", "description", "snippets", "meta"}.issubset(result)
        )
        self.assertIsInstance(result["snippets"], list)

        semantic_call = client.get.call_args_list[1]
        self.assertEqual(semantic_call.kwargs["headers"]["x-api-key"], "test-key")

    def test_semantic_scholar_survives_arxiv_failure(self):
        client = Mock()

        def get(url, **kwargs):
            if "arxiv.org" in url:
                raise requests.RequestException("arXiv unavailable")
            return FakeResponse(payload=SEMANTIC_SCHOLAR_RESPONSE)

        client.get.side_effect = get
        retriever = AcademicRetriever(
            k=1,
            http_client=client,
            max_retries=0,
            arxiv_min_interval=0,
            semantic_scholar_min_interval=0,
        )

        results = retriever.forward("Large Language Model Agents")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "semantic_scholar")

    def test_returns_empty_list_when_both_sources_fail(self):
        client = Mock()
        client.get.side_effect = requests.RequestException("network unavailable")
        retriever = AcademicRetriever(k=3, http_client=client, max_retries=0)

        self.assertEqual(retriever.forward("Large Language Model Agents"), [])

    def test_excluded_urls_are_removed(self):
        retriever = AcademicRetriever(k=3, http_client=self._client())

        results = retriever.forward(
            "Large Language Model Agents",
            exclude_urls=["https://arxiv.org/abs/2401.00001v2"],
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "semantic_scholar")

    def test_ranking_prioritizes_relevance_over_raw_citation_count(self):
        retriever = AcademicRetriever(k=2, http_client=self._client())
        relevant = retriever._document(
            title="Large Language Model Agents",
            abstract="Large language model agents plan and use tools.",
            url="https://example.org/relevant",
            source="arxiv",
            authors=[],
            year=2025,
            citation_count=20,
            paper_id="relevant",
            published_date="2025-01-01",
            pdf_url="",
            source_rank=0,
        )
        highly_cited_but_irrelevant = retriever._document(
            title="Classical Database Indexing",
            abstract="Relational query planning and B-tree index structures.",
            url="https://example.org/irrelevant",
            source="semantic_scholar",
            authors=[],
            year=2010,
            citation_count=10000,
            paper_id="irrelevant",
            published_date="2010-01-01",
            pdf_url="",
            source_rank=0,
        )

        ranked = retriever._rank(
            "Large Language Model Agents", [highly_cited_but_irrelevant, relevant]
        )

        self.assertEqual(ranked[0]["url"], "https://example.org/relevant")

    def test_ranking_uses_citations_and_recency_as_tiebreakers(self):
        retriever = AcademicRetriever(k=3, http_client=self._client())

        def paper(url, year, citations):
            return retriever._document(
                title="Language Model Agent Evaluation",
                abstract="Evaluation methods for language model agents.",
                url=url,
                source="semantic_scholar",
                authors=[],
                year=year,
                citation_count=citations,
                paper_id=url.rsplit("/", 1)[-1],
                published_date=f"{year}-01-01",
                pdf_url="",
                source_rank=0,
            )

        high_citation = paper("https://example.org/high-citation", 2020, 500)
        low_citation = paper("https://example.org/low-citation", 2020, 5)
        newer = paper("https://example.org/newer", 2025, 500)

        ranked = retriever._rank(
            "Language Model Agent Evaluation",
            [low_citation, high_citation, newer],
        )

        self.assertEqual(ranked[0]["url"], "https://example.org/newer")
        self.assertEqual(ranked[1]["url"], "https://example.org/high-citation")

    def test_usage_is_counted_and_reset(self):
        client = Mock()
        client.get.side_effect = requests.RequestException("offline")
        retriever = AcademicRetriever(
            k=1,
            http_client=client,
            max_retries=0,
            arxiv_min_interval=0,
            semantic_scholar_min_interval=0,
        )
        retriever.forward(["query one", "query two"])

        self.assertEqual(retriever.get_usage_and_reset(), {"AcademicRetriever": 2})
        self.assertEqual(retriever.get_usage_and_reset(), {"AcademicRetriever": 0})

    def test_cleans_generated_query_prefix_and_quotes(self):
        client = self._client()
        retriever = AcademicRetriever(k=1, http_client=client)

        retriever.forward('Query 1: "Large Language Model Agents"')

        arxiv_call = client.get.call_args_list[0]
        semantic_call = client.get.call_args_list[1]
        self.assertEqual(
            arxiv_call.kwargs["params"]["search_query"],
            "all:Large Language Model Agents",
        )
        self.assertEqual(
            semantic_call.kwargs["params"]["query"],
            "Large Language Model Agents",
        )

    def test_retries_429_and_respects_retry_after(self):
        client = Mock()
        sleep = Mock()
        too_many_requests = requests.RequestException("too many requests")
        too_many_requests.response = FakeResponse(status_code=429)
        client.get.side_effect = [
            FakeResponse(
                error=too_many_requests,
                status_code=429,
                headers={"Retry-After": "2"},
            ),
            FakeResponse(content=ARXIV_RESPONSE),
        ]
        retriever = AcademicRetriever(
            k=1,
            http_client=client,
            sleep_func=sleep,
            arxiv_min_interval=0,
            semantic_scholar_min_interval=0,
        )

        results = retriever._search_arxiv("agents", 3)

        self.assertEqual(len(results), 1)
        self.assertEqual(client.get.call_count, 2)
        sleep.assert_called_once_with(2.0)

    def test_repeated_query_uses_source_cache(self):
        client = self._client()
        retriever = AcademicRetriever(
            k=1,
            http_client=client,
            arxiv_min_interval=0,
            semantic_scholar_min_interval=0,
        )

        first = retriever.forward("Large Language Model Agents")
        second = retriever.forward("Large Language Model Agents")

        self.assertEqual(client.get.call_count, 2)
        self.assertEqual(first, second)

    def test_rate_limiter_spaces_requests_from_the_same_source(self):
        current_time = [0.0]
        waits = []

        def monotonic():
            return current_time[0]

        def sleep(delay):
            waits.append(delay)
            current_time[0] += delay

        retriever = AcademicRetriever(
            k=1,
            http_client=self._client(),
            sleep_func=sleep,
            monotonic_func=monotonic,
            arxiv_min_interval=3.0,
        )

        retriever._wait_for_request_slot(retriever.ARXIV_SOURCE)
        retriever._wait_for_request_slot(retriever.ARXIV_SOURCE)

        self.assertEqual(waits, [3.0])


if __name__ == "__main__":
    unittest.main()
