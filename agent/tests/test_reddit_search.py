"""Standalone smoke test for the Reddit tool -- no agent/LLM involved.

Run with:  python agent/tests/test_reddit_search.py ["search query"]
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.tools.reddit_search import search_reddit, get_reddit_context


def main() -> None:
    query = " ".join(sys.argv[1:]) or "Jalen Hurts"

    print(f"=== search_reddit({query!r}) ===\n")
    threads = search_reddit(query, limit=5, comments_per_thread=3)
    print(f"Found {len(threads)} threads\n")
    for t in threads:
        print(t.to_context_block())
        print()

    print("=== get_reddit_context(...) preview ===\n")
    context = get_reddit_context(query, num_threads=5, comments_per_thread=3)
    print(context)


if __name__ == "__main__":
    main()
