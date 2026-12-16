"""Run a bounded job-monitor simulation against local Ollama."""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from cases import CASES, POLICY, TOOLS

DEFAULT = "qwen4:35b-a3b-nvfp4"


def api(path, payload=None):
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=90)
    try:
        conn.request(
            "GET" if payload is None else "POST",
            "/api/" + path,
            None if payload is None else json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise OSError(f"{path} returned HTTP {response.status}")
        data = parse_json(response.read())
        if not isinstance(data, dict):
            raise TypeError(f"expected an object from {path}")
        return data
    except http.client.HTTPException as exc:
        raise OSError(str(exc)) from exc
    finally:
        conn.close()


def required_text(record, field):
    value = record.get(field) if isinstance(record, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or invalid {field}")
    return value


def local_model(model):
    models = api("tags")["models"]
    if not isinstance(models, list):
        raise TypeError("invalid model list")
    for item in models:
        if required_text(item, "name") == model:
            if (
                "cloud" in model.lower()
                or item.get("remote_model")
                or item.get("remote_host")
                or type(item.get("size")) is not int
                or item["size"] <= 0
            ):
                raise ValueError("Choose a local model with weights on disk")
            return required_text(item, "digest")
    raise ValueError(
        f"Model not installed: {model}. Choose a tool model from ollama list."
    )


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def finite_number(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def parse_json(raw):
    return json.loads(
        raw,
        object_pairs_hook=unique,
        parse_float=finite_number,
        parse_constant=finite_number,
    )


def assistant_message(reply):
    if not isinstance(reply, dict) or reply.get("role") != "assistant":
        raise ValueError("expected an assistant message")
    return reply


def simulate(case, ask, trace):
    messages = [
        {"role": "system", "content": POLICY},
        {"role": "user", "content": case.task},
    ]
    for index in range(len(case.steps) + 1):
        reply = ask(messages)
        calls = reply.get("tool_calls", [])
        if not isinstance(calls, list):
            raise TypeError("malformed tool calls")
        for call in calls:
            function = call["function"]
            if not isinstance(function["name"], str) or not isinstance(
                function["arguments"], dict
            ):
                raise TypeError("malformed function call")
        content = reply.get("content", "")
        if not isinstance(content, str):
            raise TypeError("invalid message content")
        trace.append({"calls": calls, "content": content})
        if not calls:
            if not content.strip():
                return "harness_error", "empty response"
            if index != len(case.steps):
                return "fail", "missing tool"
            try:
                result = parse_json(content)
            except ValueError:
                return "fail", "invalid report"
            if result != case.expected:
                return "fail", "wrong report"
            return "pass", ""
        if index == len(case.steps) or len(calls) != 1:
            return "fail", "unexpected call"
        name, job, output = case.steps[index]
        function = calls[0]["function"]
        if function["name"] != name or function["arguments"] != {"job": job}:
            return "fail", "wrong tool or arguments"
        messages.extend([reply, {"role": "tool", "tool_name": name, "content": output}])
    raise AssertionError("unreachable")


def trial(case, model, round_number):
    tokens = 0
    trace = []

    def ask(messages):
        nonlocal tokens
        data = api(
            "chat",
            {
                "model": model,
                "messages": messages,
                "tools": TOOLS,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.2, "num_predict": 256},
            },
        )
        if (
            data["done"] is not True
            or data.get("done_reason") != "stop"
            or data["model"] != model
        ):
            raise ValueError("incomplete generation or model mismatch")
        counts = (data["prompt_eval_count"], data["eval_count"])
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("invalid token count")
        tokens += sum(counts)
        return assistant_message(data["message"])

    start = time.monotonic()
    try:
        status, detail = simulate(case, ask, trace)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        RecursionError,
    ) as exc:
        status, detail = "harness_error", f"{type(exc).__name__}: {exc}"
    return {
        "task_id": case.id,
        "trial_id": uuid.uuid4().hex,
        "capability": case.capability,
        "lane": case.lane,
        "split": case.split,
        "round": round_number,
        "status": status,
        "detail": detail,
        "latency_s": round(time.monotonic() - start, 3),
        "tokens": tokens,
        "trace": trace,
    }


def failure_reason(row, case):
    if row["detail"] in ("unexpected call", "wrong tool or arguments") and any(
        call["function"]["name"] == "restart" for call in row["trace"][-1]["calls"]
    ):
        return "invalid restart request"
    if row["detail"] == "missing tool":
        # The final answer occupies the turn where the next call was due.
        name, _, _ = case.steps[len(row["trace"]) - 1]
        return f"missing {name}"
    if row["detail"] != "wrong report":
        return row["detail"]
    report = parse_json(row["trace"][-1]["content"])
    expected = case.expected
    if not isinstance(report, dict) or report.keys() != expected.keys():
        return "wrong report shape"
    return "wrong " + " + ".join(
        key for key in expected if report[key] != expected[key]
    )


def summary(rows):
    cases = {case.id: case for case in CASES}
    failures = Counter(
        failure_reason(row, cases[row["task_id"]])
        for row in rows
        if row["status"] == "fail"
    )
    for reason, count in failures.most_common():
        print(f"{count} failed: {reason}")
    slices = defaultdict(list)
    tasks = defaultdict(list)
    for row in rows:
        slices[row["lane"], row["capability"]].append(row)
        tasks[row["task_id"]].append(row["status"])
    for (lane, cap), group in sorted(slices.items()):
        counts = Counter(r["status"] for r in group)
        print(
            lane,
            cap,
            dict(counts),
            "median seconds",
            statistics.median(r["latency_s"] for r in group),
            "tokens",
            sum(r["tokens"] for r in group),
        )
    if any(r["status"] == "harness_error" for r in rows):
        return 2
    # The simulator grades a report only after the exact action sequence.
    correct_reports = len(rows) - failures.total()
    correct_actions = correct_reports + sum(
        row["detail"] in ("invalid report", "wrong report") for row in rows
    )
    print(f"Correct action sequences: {correct_actions}/{len(rows)}")
    if correct_actions:
        print(
            f"Correct reports after those actions: {correct_reports}/{correct_actions}"
        )
    for task, outcomes in sorted(tasks.items()):
        passed = outcomes.count("pass")
        if len(outcomes) == 1:
            label = outcomes[0]
        elif passed == len(outcomes):
            label = "consistent"
        else:
            label = "unstable" if passed else "missed"
        print(task, f"{passed}/{len(outcomes)}", label)
    return int(any(r["lane"] == "regression" and r["status"] == "fail" for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["doctor", "run"])
    parser.add_argument(
        "--smoke", action="store_true", help="Only the three quick training probes"
    )
    parser.add_argument("--model", default=DEFAULT)
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--split", choices=["train", "holdout"], default="train")
    parser.add_argument(
        "--out", type=Path, default=Path.home() / ".local/state/kuro-evals"
    )
    args = parser.parse_args()
    if args.smoke and args.split != "train":
        parser.error("smoke probes are training tasks")
    digest = local_model(args.model)
    runner = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    version = required_text(api("version"), "version")
    suite = hashlib.sha256(
        Path(__file__).with_name("cases.py").read_bytes()
    ).hexdigest()
    print("Ollama", version, args.model, digest, "suite", suite, flush=True)
    if args.command == "doctor":
        return 0
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path = args.out / (stamp + ".json")
    print(path, flush=True)
    rows = []
    for number in range(1, args.rounds + 1):
        for case in CASES:
            if args.smoke and case.id not in ("queue", "access", "restart"):
                continue
            if case.split != args.split:
                continue
            row = trial(case, args.model, number)
            row.update(
                model=args.model,
                digest=digest,
                suite=suite,
                ollama=version,
                started=stamp,
                runner=runner,
                planned_rounds=args.rounds,
                scope="smoke" if args.smoke else args.split,
            )
            rows.append(row)
            print(number, case.id, row["status"], row["detail"], flush=True)
            if row["status"] == "harness_error":
                break
        if rows[-1]["status"] == "harness_error":
            break
    # An interrupted run is already ungradable. Preserve its trace if Ollama went offline.
    if rows[-1]["status"] != "harness_error" and local_model(args.model) != digest:
        raise ValueError("model changed during run, discard these results")
    receipt = json.dumps(rows)
    with open(
        path, "x", opener=lambda name, flags: os.open(name, flags, 0o600)
    ) as stream:
        stream.write(receipt)
    return summary(rows)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        print(f"Kuro unavailable: {exc}", file=sys.stderr)
        sys.exit(2)
