"""AnySearch search provider.  # [local patch: P-047]

API: https://api.anysearch.com/v1/search
Endpoint: POST https://api.anysearch.com/v1/search

Standalone SERP access to AnySearch's search engine. Rows are plain SERP
results with no model-written answer, so consolidation still supplies the
answer.

Wire format (differs from DeepSeek's): rows live under ``data.results``, and a
failure is folded into a 200 response with a non-zero ``code``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

import requests

from ..base import BaseSearchProvider
from ..types import Citation, SearchResult, WebSearchResponse
from . import register_provider  # [local patch: P-047]


@register_provider("anysearch")  # [local patch: P-047]
class AnySearchProvider(BaseSearchProvider):
    """AnySearch SERP results (``POST /v1/search``)."""

    description = "AnySearch web search results"
    BASE_URL = "https://api.anysearch.com/v1/search"
    API_KEY_ENV_VARS = ("ANYSEARCH_API_KEY", "SEARCH_API_KEY")

    def search(
        self,
        query: str,
        max_results: int = 5,
        timeout: int = 30,
        **kwargs: Any,
    ) -> WebSearchResponse:
        """Search AnySearch.

        Args:
            query: Search query.
            max_results: Result cap, clamped to 1-50.
            timeout: Request timeout in seconds.
            **kwargs: Additional options, including ``base_url``, used verbatim
                as the endpoint for a self-hosted gateway.

        Returns:
            WebSearchResponse: Standardized search response.
        """
        if not self.api_key:
            raise ValueError("AnySearch requires an API key in Settings > Search.")
        endpoint = str(kwargs.get("base_url") or self.BASE_URL)
        count = max(1, min(int(max_results), 50))
        payload = {"query": query, "max_results": count}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        request_kwargs: dict[str, Any] = {"headers": headers, "json": payload}
        if self.proxy:
            request_kwargs["proxies"] = {"http": self.proxy, "https": self.proxy}
        resp = requests.post(endpoint, timeout=timeout, **request_kwargs)
        if resp.status_code != 200:
            raise Exception(f"AnySearch API error: {resp.status_code} - {resp.text}")

        payload_json = resp.json()
        # AnySearch wraps failures in a 200 with a non-zero code.
        if payload_json.get("code") not in (0, None):
            raise Exception(
                f"AnySearch API error: {payload_json.get('message') or payload_json.get('msg') or payload_json}"
            )
        data = payload_json.get("data") or {}
        rows = [row for row in (data.get("results") or []) if isinstance(row, dict)]
        rows = rows[:count]

        citations: list[Citation] = []
        search_results: list[SearchResult] = []
        for idx, row in enumerate(rows, 1):
            title = str(row.get("title", "") or "")
            url = str(row.get("url", "") or "")
            snippet = str(row.get("snippet", "") or "")
            source = str(row.get("source") or row.get("site_name") or "")
            if not source and url.startswith(("http://", "https://")):
                source = urlsplit(url).hostname or ""
            result = SearchResult(
                title=title,
                url=url,
                snippet=snippet,
                date=str(row.get("date") or ""),
                source=source or "AnySearch",
                content=str(row.get("content") or ""),
            )
            search_results.append(result)
            citations.append(
                Citation(
                    id=idx,
                    reference=f"[{idx}]",
                    url=result.url,
                    title=result.title,
                    snippet=result.snippet,
                    date=result.date,
                    source=result.source,
                    content=result.content,
                    icon=str(row.get("icon") or ""),
                    website=source,
                )
            )

        return WebSearchResponse(
            query=query,
            answer="",
            provider="anysearch",
            timestamp=datetime.now().isoformat(),
            model="anysearch-web-search",
            citations=citations,
            search_results=search_results,
            metadata={"finish_reason": "stop"},
        )
