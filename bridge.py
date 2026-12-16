"""Drive a single synthetic case over JSON lines, without starting another program."""

import argparse
import json
import sys

from cases import CASES, TOOLS
from kuro import assistant_message, simulate, unique


def exchange(messages):
    print(json.dumps({"messages": messages, "tools": TOOLS}), flush=True)
    raw = sys.stdin.buffer.readline(65537)
    if not raw.endswith(b"\n") or len(raw) > 65536:
        raise ValueError("missing or oversized reply")
    return assistant_message(json.loads(raw.decode("utf-8"), object_pairs_hook=unique))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[case.id for case in CASES])
    task = parser.parse_args().task
    case = next(c for c in CASES if c.id == task)
    try:
        status, reason = simulate(case, exchange, [])
    except (ValueError, TypeError, IndexError, KeyError, AttributeError):
        status, reason = "harness_error", "invalid assistant envelope or closed input"
    print(json.dumps({"status": status, "detail": reason}), flush=True)
    return {"pass": 0, "fail": 1, "harness_error": 2}[status]


if __name__ == "__main__":
    sys.exit(main())
