"""Regrade a complete Kuro run offline against the current fixtures."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from cases import CASES
from kuro import simulate, summary, unique


def replay(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty or invalid run")
    first = rows[0]
    scope = first["scope"]
    rounds = first["planned_rounds"]
    if (
        type(rounds) is not int
        or not 1 <= rounds <= 5
        or scope not in ("smoke", "train", "holdout")
    ):
        raise ValueError("invalid scope or round count")
    suite = hashlib.sha256(
        Path(__file__).with_name("cases.py").read_bytes()
    ).hexdigest()
    if first["suite"] != suite:
        raise ValueError("suite changed")
    cases = {
        c.id: c
        for c in CASES
        if (
            c.id in ("queue", "access", "restart")
            if scope == "smoke"
            else c.split == scope
        )
    }
    remaining = {(task, n) for task in cases for n in range(1, rounds + 1)}
    seen = set()
    for row in rows:
        for field in (
            "scope",
            "planned_rounds",
            "suite",
            "runner",
            "started",
            "model",
            "digest",
            "ollama",
        ):
            if row[field] != first[field]:
                raise ValueError("mixed runs")
        key = (row["task_id"], row["round"])
        if key not in remaining or row["trial_id"] in seen:
            raise ValueError("duplicate or unexpected trial")
        remaining.remove(key)
        seen.add(row["trial_id"])
        case = cases[row["task_id"]]
        if (row["lane"], row["capability"], row["split"]) != (
            case.lane,
            case.capability,
            case.split,
        ):
            raise ValueError("case metadata changed")
        if row["status"] not in ("pass", "fail"):
            raise ValueError("ungraded trial")
        turns = iter(row["trace"])

        def read_turn(_, stream=turns):
            turn = next(stream)
            return {"content": turn["content"], "tool_calls": turn["calls"]}

        status, detail = simulate(case, read_turn, [])
        if list(turns) or (status, detail) != (row["status"], row["detail"]):
            raise ValueError(f"trace disagrees with result for {case.id}")
    if remaining:
        raise ValueError("missing trials")
    return summary(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        sys.exit(replay(json.loads(args.receipt.read_text(), object_pairs_hook=unique)))
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        AttributeError,
        StopIteration,
    ) as exc:
        print(f"Cannot verify run: {type(exc).__name__} {exc}", file=sys.stderr)
        sys.exit(2)
