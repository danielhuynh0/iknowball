"""OpenAI-powered agent loop for iknowball, built on pydantic-ai
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage

from agent.tools.reddit_search import get_reddit_context

load_dotenv()

logger = logging.getLogger(__name__)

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
    logger.info("search_reddit(query=%r, num_threads=%d)", query, num_threads)
    result = get_reddit_context(query=query, num_threads=num_threads)
    logger.debug("search_reddit result:\n%s", result)
    return result


def run_agent(user_message: str) -> str:
    result = fantasy_agent.run_sync(user_message)
    return result.output


def _print_reasoning_trace(messages: list[ModelMessage]) -> None:
    """Dump the full request/response history: system/user prompts, tool
    calls with their arguments, tool return content, and model text."""
    print("\n=== reasoning trace ===", file=sys.stderr)
    for msg in messages:
        for part in msg.parts:
            kind = getattr(part, "part_kind", type(part).__name__)
            if kind in ("system-prompt", "user-prompt"):
                print(f"[{kind}] {part.content}", file=sys.stderr)
            elif kind == "text":
                print(f"[model text] {part.content}", file=sys.stderr)
            elif kind == "tool-call":
                print(f"[tool call] {part.tool_name}({part.args})", file=sys.stderr)
            elif kind == "tool-return":
                print(f"[tool return] {part.tool_name} ->\n{part.content}", file=sys.stderr)
            else:
                print(f"[{kind}] {part}", file=sys.stderr)
    print("=== end trace ===\n", file=sys.stderr)


DEFAULT_TEST_PROMPT = "Should I draft Jalen Hurts or Caleb Williams in a redraft league?"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Ask the iknowball fantasy football agent a question.")
    parser.add_argument("query", nargs="*", help="Your question (defaults to a sample draft-comparison prompt)")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Log tool calls/results (including raw Reddit tool output) and print the full reasoning trace",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    query = " ".join(args.query) or DEFAULT_TEST_PROMPT
    print(f"> {query}\n", file=sys.stderr)

    result = fantasy_agent.run_sync(query)

    if args.debug:
        _print_reasoning_trace(result.all_messages())

    print(result.output)


if __name__ == "__main__":
    main()
