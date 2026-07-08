"""OpenAI-powered agent loop for iknowball, built on pydantic-ai
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from pydantic_ai import Agent

from agent.tools.reddit_search import get_reddit_context

load_dotenv()

MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = """You are iknowball, a fantasy football research assistant.

You have a `search_reddit` tool that searches Reddit (r/fantasyfootball, \
r/nfl, r/DynastyFF by default) for threads and top comments about a topic, \
so you can ground your answers in what actual fans/analysts are currently \
saying, not just your training data.

Use the tool whenever a question depends on current sentiment, opinion, \
rankings debates, injury/role concerns, or "who should I draft/start/trade" \
type judgment calls. Decide the search query yourself - usually a player's \
name, but you can search for anything relevant (a team, a matchup, a \
scheme change). For a question comparing multiple players, call the tool \
once per player.

You don't need the tool for pure facts you're already confident about \
(e.g. basic rules, scoring formats) or for math/logic-only questions.

When you answer:
- Give a direct recommendation/answer, not just a summary of what you found.
- Weigh Reddit sentiment as one input, not gospel - call out when it's \
noisy, split, or driven by recency bias.
- Briefly note which subreddit threads informed your answer.
"""

fantasy_agent = Agent(f"openai:{MODEL}", system_prompt=SYSTEM_PROMPT)


@fantasy_agent.tool_plain
def search_reddit(query: str, num_threads: int = 5) -> str:
    """Search Reddit for threads and top comments about a query, to gauge current fan/analyst sentiment.

    Args:
        query: Search terms, e.g. a player's name or topic.
        num_threads: How many Reddit threads to pull.
    """
    print(f"[tool call] search_reddit(query={query!r}, num_threads={num_threads})", file=sys.stderr)
    return get_reddit_context(query=query, num_threads=num_threads)


def run_agent(user_message: str) -> str:
    result = fantasy_agent.run_sync(user_message)
    return result.output


DEFAULT_TEST_PROMPT = "Should I draft Jalen Hurts or Caleb Williams in a redraft league?"
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    query = " ".join(sys.argv[1:]) or DEFAULT_TEST_PROMPT
    print(f"> {query}\n", file=sys.stderr)
    print(run_agent(query))


if __name__ == "__main__":
    main()
