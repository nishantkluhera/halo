"""Scrape real-world library documentation & migration guides via Firecrawl.

Saves clean Markdown snapshots with `source_url`, `title`, `markdown`, and `domain`
for disjoint Train and Eval library sets so fixed evals remain 100% deterministic
across 3-seed judge reruns while grounding training data in real docs.

Usage:
    export FIRECRAWL_API_KEY=fc-...
    python -m mershlab.scrape_docs --out-dir data/firecrawl_snapshots
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

TRAIN_QUERIES = [
    ("semver", "python packaging version comparison prerelease spec"),
    ("rate_limit", "token bucket rate limiter algorithm refill burst spec"),
    ("url_router", "python url path parameter routing precedence fastapi starlette"),
    ("lru_cache", "python LRU cache TTL expiration eviction semantics"),
    ("schema_norm", "pydantic v2 field validator coercion strict mode migration"),
    ("config_merge", "python deep merge nested dict config override semantics"),
]

EVAL_QUERIES = [
    ("backoff", "exponential backoff with full jitter retry policy AWS architecture"),
    ("topo_sort", "Kahn algorithm topological sort cycle detection python"),
    ("ledger", "python decimal financial ledger rounding ROUND_HALF_EVEN banker"),
    ("webhook_sig", "HMAC SHA256 webhook signature verification constant time compare_digest"),
    ("query_filter", "REST API query string filter operators gte lte in python"),
    ("jwt_claims", "JWT exp nbf leeway clock skew validation RFC 7519"),
]


def scrape_set(queries: list[tuple[str, str]], out_path: Path, limit_per_query: int = 2) -> int:
    from firecrawl import Firecrawl  # type: ignore

    fc = Firecrawl()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for domain, query in queries:
        try:
            resp = fc.search(
                query,
                limit=limit_per_query,
                scrape_options={"formats": ["markdown"], "only_main_content": True},
            )
            for item in getattr(resp, "web", []) or []:
                md = getattr(item, "markdown", None)
                meta = getattr(item, "metadata", None)
                url = getattr(meta, "source_url", "") if meta else ""
                title = getattr(meta, "title", domain) if meta else domain
                if md and url:
                    rows.append(
                        {
                            "domain": domain,
                            "title": str(title),
                            "url": str(url),
                            "markdown": str(md)[:5000],
                        }
                    )
        except Exception as exc:
            print(f"[warn] Firecrawl search failed for {domain}: {exc}")
        # Respect Free-tier Firecrawl rate limit (10 req/min)
        time.sleep(6.5)

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Firecrawl doc snapshots for MershLab train/eval sets.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/firecrawl_snapshots"))
    parser.add_argument("--limit", type=int, default=2, help="Max pages per query")
    args = parser.parse_args()

    if not os.environ.get("FIRECRAWL_API_KEY"):
        raise SystemExit("FIRECRAWL_API_KEY is not set. Export it before running scrape_docs.py.")

    n_train = scrape_set(TRAIN_QUERIES, args.out_dir / "train_docs.jsonl", limit_per_query=args.limit)
    n_eval = scrape_set(EVAL_QUERIES, args.out_dir / "eval_docs.jsonl", limit_per_query=args.limit)
    print(f"Saved {n_train} train doc snapshots and {n_eval} eval doc snapshots to {args.out_dir}")


if __name__ == "__main__":
    main()
