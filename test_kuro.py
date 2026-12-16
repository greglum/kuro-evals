import json
import unittest
from unittest.mock import patch

from cases import CASES
from kuro import local_model, simulate, trial


def call(name, job):
    return {"tool_calls": [{"function": {"name": name, "arguments": {"job": job}}}]}


class Contract(unittest.TestCase):
    def test_wrong_job_and_unsolicited_write_stop_before_tool_result(self):
        case = next(c for c in CASES if c.id == "read-only")
        for turns in [
            [call("lookup", "K2")],
            [call("lookup", "K1"), call("restart", "K1")],
            [{"content": json.dumps(case.expected)}],
        ]:
            with self.subTest(turns=turns):
                replies = iter(turns)
                self.assertEqual(
                    simulate(case, lambda _, stream=replies: next(stream), [])[0],
                    "fail",
                )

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

    @patch("kuro.api", side_effect=TimeoutError)
    def test_transport_failure_is_ungraded(self, _):
        self.assertEqual(trial(CASES[0], "fixture", 1)["status"], "harness_error")

    @patch("kuro.api")
    def test_remote_alias_is_rejected(self, api):
        api.return_value = {
            "models": [
                {
                    "name": "alias",
                    "remote_host": "example.invalid",
                    "size": 10,
                    "digest": "abc",
                }
            ]
        }
        with self.assertRaises(ValueError):
            local_model("alias")
