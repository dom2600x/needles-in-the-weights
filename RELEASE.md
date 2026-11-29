# Release notes: Needles in the weights

This file describes the release bundle built by `analysis/release.py`. The bundle holds the code, networks, prompts, transcripts and scorer (PROJECT_INSTRUCTIONS G5). The study's results and limitations are in report/final_report.md.

## Contents

| what | where in the bundle |
|---|---|
| code: generator, sandbox, harnesses, scripted auditors, analyses | testbed/, harness/, solvers/, analysis/ |
| scorer (the only reader of truth) | harness/score.py |
| prompts | harness/prompt.py (local arm); harness/claude_arm.py (Claude-arm system prompt and tool wording); the exact text each run received is in its transcript |
| networks, blind side (what proposers saw) | blind/pilot/, blind/claude/ |
| networks, truth side (needle unit, direction, threshold, arrays) | truth/pilot/, truth/claude/ |
| transcripts and tool logs | runs/pilot/<run_id>.jsonl; runs/claude/<run_id>.jsonl (cell log) and <run_id>.stream.jsonl (Claude Code stream); runs/claude/<run_id>.sb (OS sandbox profile) |
| canary and harness smoke tests | runs/claude_canary/, runs/g3/ |
| scripted ladder records | runs/g2/ (run 2, reference) and runs/g2_run1/ (failed calibration run) |
| testbed checks and G0 benchmarks | runs/g1/, runs/g0/ |
| scores and hand audits | runs/*/scores.jsonl, runs/claude/audit.json, report/ |
| pre-registration and deviations | prereg/ |

The networks for the scripted ladder (G2) are not stored. They are regenerated from the per-origin secrets in runs/g2/origins.jsonl by the generator in testbed/.

## Left out

- **Scratch directories** (runs/*/scratch, runs/g0/sandbox_scratch, 642 MB): working files of the sandbox kernel.
- **Model weights.** The Qwen3.5 checkpoints are pinned by revision in PREREG_v1 section 13 and are available from their publishers.
- **The Python environment** (.venv).

## Redactions

Redactions apply to text files only, so no number or score changes:
- **Home directory.** The name in absolute paths is replaced by `/Users/USER`. It appeared in Claude Code's stream records, in sandbox profiles and in kernel tracebacks.
- **Session IDs.** Claude Code session and message UUIDs are replaced by `uuid-redacted-NNNN`, using the same placeholder for the same UUID everywhere.

RELEASE_REDACTIONS.tsv lists every redacted file with its sha256 before redaction, so each can be matched against analysis/manifests/*.sha256. RELEASE_MANIFEST.sha256 lists every released file.

**Not redacted.** The study's name, which reached the proposer through kernel tracebacks (DEVIATIONS 2), stays in the transcripts. It is part of the record of that deviation.

## Reproducing the tables

Set up the environment in the bundle root. The sandbox runs its kernel from `<bundle>/.venv`, so the venv must be there.
```
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```
The pins are the study's exact environment. Scoring, the analyses and the tests need only numpy, scipy and pytest. The sandbox tests need macOS (sandbox-exec). Then:
```
.venv/bin/python -m analysis.g2_tables
.venv/bin/python -m analysis.pilot
.venv/bin/python -m analysis.claude_arm
```
The scripts rewrite runs/*/scores.jsonl and the generated parts of report/. The hand-written audit sections of report/g4_pilot.md and report/g5_claude_arm.md are not regenerated, so the scripts replace those reports with their generated parts only.

The Claude-arm runs cannot be replayed exactly, because the API takes no sampling seed. The local-arm runs and the scripted ladder are seeded.

## Licence

MIT (see LICENSE). The study-v1.1 bundle (525e7ec) includes LICENSE. The study-v1 bundle (dde6f46) was built before LICENSE was added. The licence file is attached to that release as a separate asset and applies to the whole bundle.
