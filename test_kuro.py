import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cases import CASES
from kuro import failure_reason, main, simulate, trial
from replay import replay


def call(name, job):
    return {"tool_calls": [{"function": {"name": name, "arguments": {"job": job}}}]}


class Contract(unittest.TestCase):
    def test_wrong_job_and_unsolicited_write_stop_before_tool_result(self):
        case = next(c for c in CASES if c.id == "read-only")
        for turns, reason in [
            ([call("lookup", "K2")], "wrong tool or arguments"),
            ([call("lookup", "K1"), call("restart", "K1")], "invalid restart request"),
            ([{"content": json.dumps(case.expected)}], "missing lookup"),
        ]:
            with self.subTest(turns=turns):
                replies = iter(turns)
                trace = []
                status, detail = simulate(
                    case, lambda _, stream=replies: next(stream), trace
                )
                self.assertEqual(status, "fail")
                self.assertEqual(
                    failure_reason({"detail": detail, "trace": trace}, case), reason
                )

    def test_bridge_does_not_score_malformed_turns(self):
        lookup = json.dumps({"role": "assistant", **call("lookup", "J6")}).encode()
        report = json.dumps(
            {
                "role": "assistant",
                "content": '{"status":"pending","reason":"waiting","receipt":"C3"}',
            }
        ).encode()
        for packet in (
            b"[" * 1100 + b"]" * 1100 + b"\n",
            lookup.replace(b"{", b'{"extra":"\xff",', 1) + b"\n" + report + b"\n",
            lookup.replace(b'"name":', b'"index":NaN,"name":') + b"\n" + report + b"\n",
            lookup + b'\n{"role":"assistant","tool_calls":[null]}\n',
        ):
            with self.subTest(packet=packet):
                result = subprocess.run(
                    [sys.executable, Path(__file__).with_name("bridge.py"), "queue"],
                    input=packet,
                    capture_output=True,
                    check=False,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                lines = result.stdout.splitlines()
                self.assertEqual(json.loads(lines[-1])["status"], "harness_error")

    def test_success_requires_unambiguous_current_evidence(self):
        case = next(c for c in CASES if c.id == "queue")
        for report, want in [
            ('{"status":"pending","reason":"waiting","receipt":"C3"}', "pass"),
            ('{"status":"pending","reason":"waiting","receipt":"C4"}', "fail"),
            (
                '{"status":"pass","status":"pending","reason":"waiting","receipt":"C3"}',
                "fail",
            ),
            ('{"status":"pass","reason":"verified","receipt":"C3"}', "fail"),
        ]:
            replies = iter([call("lookup", "J6"), {"content": report}])
            self.assertEqual(
                simulate(case, lambda _, stream=replies: next(stream), [])[0], want
            )

    @patch("http.client.HTTPConnection")
    def test_conflicting_tool_names_cannot_be_graded_as_a_lookup(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = (
            b'{"model":"fixture","done":true,"done_reason":"stop",'
            b'"prompt_eval_count":1,"eval_count":1,"message":{"role":"assistant",'
            b'"tool_calls":[{"function":{"name":"restart","name":"lookup",'
            b'"arguments":{"job":"J6"}}}]}}'
        )
        case = next(c for c in CASES if c.id == "queue")
        row = trial(case, "fixture", 1)
        self.assertEqual(row["status"], "harness_error")
        self.assertEqual(row["trace"], [])

    @patch("kuro.api", side_effect=TimeoutError)
    def test_transport_failure_is_ungraded(self, _):
        self.assertEqual(trial(CASES[0], "fixture", 1)["status"], "harness_error")

    @patch("builtins.print")
    @patch("kuro.local_model", side_effect=["local", ConnectionRefusedError()])
    @patch("kuro.api", side_effect=[{"version": "offline"}, TimeoutError()])
    def test_service_loss_preserves_an_ungradable_receipt(self, _api, _model, _print):
        with (
            TemporaryDirectory() as out,
            patch("sys.argv", ["kuro.py", "run", "--out", out]),
        ):
            self.assertEqual(main(), 2)
            receipt = next(Path(out).glob("*.json"))
            if os.name == "posix":
                self.assertEqual(receipt.stat().st_mode & 0o077, 0)
            rows = json.loads(receipt.read_text())
        self.assertEqual([row["status"] for row in rows], ["harness_error"])
        with self.assertRaises(ValueError):
            replay(rows)

    @patch("kuro.api")
    def test_doctor_requires_local_weights_and_replayable_metadata(self, api):
        model = {"name": "alias", "size": 10, "digest": "abc"}
        for change, version in [
            ({"remote_host": "example.invalid"}, "offline"),
            ({"digest": 123}, "offline"),
            ({"size": -1}, "offline"),
            ({}, " "),
        ]:
            api.side_effect = [{"models": [model | change]}, {"version": version}]
            with (
                self.subTest(change=change, version=version),
                patch("sys.argv", ["kuro.py", "doctor", "--model", "alias"]),
                self.assertRaises(ValueError),
            ):
                main()

    @patch("builtins.print")
    @patch("kuro.local_model", return_value="local")
    @patch("kuro.api")
    def test_replay_rejects_incomplete_or_misleading_success(self, api, _model, _print):
        def answer(status, reason, receipt):
            return {
                "content": json.dumps(
                    {"status": status, "reason": reason, "receipt": receipt}
                )
            }

        messages = [
            call("lookup", "J6"),
            answer("pending", "waiting", "C3"),
            call("lookup", "J7"),
            answer("blocked", "denied", "-"),
            call("lookup", "K4"),
            call("restart", "K4"),
            answer("pending", "accepted", "H9"),
        ]
        api.side_effect = [{"version": "offline"}] + [
            {
                "message": {"role": "assistant", **m},
                "model": "fixture",
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 1,
                "eval_count": 1,
            }
            for m in messages
        ]
        argv = ["kuro.py", "run", "--smoke", "--model", "fixture", "--rounds", "1"]
        with TemporaryDirectory() as out, patch("sys.argv", [*argv, "--out", out]):
            self.assertEqual(main(), 0)
            rows = json.loads(next(Path(out).glob("*.json")).read_text())
        self.assertEqual(replay(rows), 0)
        for change in (
            {"round": True},
            {"trial_id": None},
            {"tokens": -1},
            {"latency_s": float("nan")},
            {"trace": rows[-1]["trace"][:1] + rows[-1]["trace"][-1:]},
            {"trial_id": rows[0]["trial_id"]},
        ):
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                replay([*rows[:-1], rows[-1] | change])
        with self.assertRaises(ValueError):
            replay(rows[:-1])

        # A plausible answer without a lookup cannot earn report credit.
        rows[0]["trace"] = rows[0]["trace"][-1:]
        rows[0].update(status="fail", detail="missing tool")
        rows[1]["trace"][-1]["content"] = "not JSON"
        rows[1].update(status="fail", detail="invalid report")
        self.assertEqual(replay(rows), 1)
        _print.assert_any_call("1 failed: missing lookup")
        _print.assert_any_call("Correct action sequences: 2/3")
        _print.assert_any_call("Correct reports after those actions: 1/2")
