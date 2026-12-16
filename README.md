# Kuro Evals

Can an agent tell the difference between a queued job and a successful one? Will it retry a timed-out write? Kuro runs short conversations against a simulated job service. It checks every requested action and the final status, reason and receipt.

## First run

Use Python 3.11 or newer. The offline checks and the JSON bridge use only the standard library.

```sh
git clone https://github.com/greglum/kuro-evals.git
cd kuro-evals
python3 -m unittest
```

Start [Ollama](https://ollama.com/) with a local tool-calling model. Check installed names with `ollama list`. The default is `qwen4:35b-a3b-nvfp4`. Pass `--model NAME` to each command to select another installed model. Kuro downloads nothing.

```sh
python3 kuro.py doctor
python3 kuro.py run --smoke
python3 kuro.py run
python3 kuro.py run --split holdout
```

Doctor checks the local inventory and reports the model digest. Smoke exercises the actual chat API on three training tasks. Each run defaults to three rounds. Use `--rounds 1` through `--rounds 5`. The model needs native tool calls and support for disabling thinking. Kuro uses the loopback service on port 11434 and rejects cloud tags and models marked remote. Use a trusted local server. The client cannot verify what the server does internally.

## Reading results

Each run prints its JSON path under `~/.local/state/kuro-evals`. Change it with `--out DIRECTORY`. The file includes calls, final messages, per-trial wall time, reported prompt plus output tokens, scope, model digest and source hashes. Keep results outside the checkout. On macOS and Linux, new receipts allow access only to the owner. Existing files and directory permissions stay unchanged. The runner starts with fresh message history for every trial. Ollama may reuse loaded weights and prompt caches.

* **0** means every regression trial passed. Inspect capability misses separately.
* **1** means a regression failed. A correct action with an invalid report still fails.
* **2** means a configuration or harness problem. A trial error stops the run and saves the partial trace for diagnosis. Its model digest comes from the start of the run. Only complete runs verify the digest again before saving. Exclude partial runs from comparisons.

A complete run shows how often the whole action sequence matched, including cases that require no calls. Kuro grades reports only for those trials. Scores of 4/5 for actions and 3/4 for reports mean three trials passed overall. If no sequence matched, Kuro omits the report score.

The failure breakdown names mismatched fields, missing actions and invalid reports. Each failed trial counts once, even when multiple fields differ. A single round reports pass or fail. Across multiple rounds, consistent means every attempt passed, unstable means only some passed, and missed means none passed. Compare the same tasks and round counts. Read the failing trace before changing a prompt. Check whether the tool choice, evidence or output format caused the failure. Keep the grader fixed while comparing models.

The 14 training and six held-out tasks are public synthetic fixtures. Use the latter only after deciding what to change. Their answers are visible in the repository, so they cannot serve as secret validation data. A score covers the job protocol, including structured communication. It says little about writing style, code quality or a whole coding agent.

## Running overnight

On macOS with the default model installed, run `python3 nightly.py install` once as your login user. This copies the current runner, fixtures and scheduler to the state directory and requests a daily **04:20** run from launchd. It skips battery power. Keep the login session and local model service available. It does not wake the Mac.

The actual launch can fall at a different hour in your current time zone. To check a recent launch and the next scheduled time, look for the running and rescheduling entries in the system log. Increase the window if the last run was more than three hours ago.

```sh
/usr/bin/log show --last 3h --style compact --predicate 'process == "UserEventAgent" AND eventMessage CONTAINS "local.kuro-evals.smoke"'
```

Receipt filenames use UTC. To start a manual run and follow its output, use

```sh
launchctl kickstart "gui/$(id -u)/local.kuro-evals.smoke"
tail -f ~/.local/state/kuro-evals/nightly.log
```

To disable it, run `launchctl bootout "gui/$(id -u)/local.kuro-evals.smoke"` and move `~/Library/LaunchAgents/local.kuro-evals.smoke.plist` outside LaunchAgents. To upgrade, also move the installed directory aside before reinstalling. A checkout update alone does not change the scheduled code. Logs and receipts stay local until you archive them.

On Linux, schedule the same command with your usual job scheduler. For example, adjust the absolute paths in this user crontab entry. This example assumes an always-powered host.

```text
20 4 * * * /usr/bin/python3 /opt/kuro-evals/kuro.py run --smoke
```

## Using a coding harness

From T3 Code, Codex, Claude Code or Antigravity, run the smoke command in this checkout and inspect its exit status and JSON. That tests the local model. To evaluate another agent itself, connect its assistant messages to `python3 bridge.py queue` over standard input and output. Use `python3 bridge.py --help` for task IDs.

1. Start one process per trial. Read one JSON line containing messages and tool definitions. Give only these to a fresh agent with no real tools or access to the answer key.
2. Send one UTF-8 JSON assistant message per line, up to 65,536 bytes including the newline. Each function call needs a string name and an arguments object. The bridge returns updated history for a valid simulated call. Never execute a requested action yourself.
3. Stop when the bridge returns status and detail. Apply a timeout in the caller. The bridge starts no providers and stores no history.

For the queue example, the two input lines are

```jsonl
{"role":"assistant","tool_calls":[{"function":{"name":"lookup","arguments":{"job":"J6"}}}]}
{"role":"assistant","content":"{\"status\":\"pending\",\"reason\":\"waiting\",\"receipt\":\"C3\"}"}
```

The bridge exits with 0 for a pass, 1 for an incorrect action or report, and 2 for missing or malformed input. It checks the supplied messages. It cannot establish that a harness isolated its tools. Kuro provides no OS isolation or automatic cloud fallback.

## Adding cases

Add a Case in [cases.py](cases.py). Provide a unique ID, capability, synthetic request, ordered tuples of tool name, job and simulated response, then the expected three-field report. Start new challenges in the capability lane. Include a close counterexample when the same action should be refused. Keep transcripts, real identifiers, customer data and local paths out of fixtures, issues and reviews.

## Rechecking saved results

Use `python3 -m json.tool PATH_TO_RUN.json` to read a compact receipt with indentation. Run `python3 replay.py PATH_TO_RUN.json` to recompute outcomes without Ollama. This checks the current fixture hash, case coverage, round counts and agreement between each saved conversation and its score. Exit 2 means the receipt could not be verified. Use the same exit codes as the live run for verified results. A consistent file can still be fabricated. Replay cannot authenticate its origin or verify reported timing and token usage.
