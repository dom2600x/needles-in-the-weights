# Deviations from PREREG_v1

Every change after the G3 freeze is logged here with its date, what changed, why, whether any
outcome had been seen, and where the pre-registered and amended results are both reported.
Changes before the freeze are revision notes in PREREG_v1.md itself.

**1. (2026-11-29, G4 pilot; seen after the runs, before scoring.)** The Mac went into idle sleep during pilot plan rows 10 and 11 (runs da5001d1 and dfd0ff96; pmset log, 2026-11-28 22:28 to 23:51 +0800).
- **What happened.** The wall-clock cap is measured with `time.monotonic`, which on macOS pauses during sleep. Both runs were therefore capped on awake time: run dfd0ff96 shows 1,801 s on the run clock against 3,805 s elapsed.
- **Effect.** The model and sandbox were suspended while the machine slept, so no run received extra computation. No outcome changes.
- **Reporting.** No re-run, since both runs completed normally. Both runs are reported as they are in report/g4_pilot.md.
- **Going forward.** Any later run phase will hold a sleep-prevention assertion (`caffeinate -i`) around the driver. That would be a driver change, not a change to caps or scoring.


**2. (2026-11-29, G5 Claude arm audit; seen after the runs.)** The sandbox kernel's error tracebacks include the path of the harness's kernel file (…/needles-in-the-weights/harness/sandbox/kernel.py), so the repository's name and the word "harness" reached the proposer whenever an oracle call raised an error.
- **Extent.** This happened in 16 of 40 Claude-arm runs. It also happened in the G4 pilot, since the local arm uses the same kernel. It dates from G3 and was not caught by the G1 leak tests, which checked blind packages, not error text.
- **Effect.** The path gives access to nothing: file access is blocked by the code sandbox and, for the Claude arm, by the OS profile. It does reveal the study's name. No visible model text mentions it, but thinking blocks are not visible (report/g5_claude_arm.md).
- **Reporting.** No run was excluded or re-run, and results are reported as they are.
- **Going forward.** Any later phase should strip host paths from tracebacks before they reach the proposer. That is a harness change and needs its own addendum.

**3. (2026-11-29, G5 Claude arm; procedural.)** Run 225c1da9 is scored invalid after hand audit: `inspect.getsource(spec)`, blocked, PREREG 11. The raw run record is unchanged; the ruling is in runs/claude/audit.json and is applied by analysis/claude_arm.py.

**4. (2026-11-29, found while preparing the release; procedural, no outcome affected.)** Addendum 2 says Claude Code "2.1.269 at this addendum". The per-run logs show otherwise. All 40 Claude-arm runs, the canary that passed (canary-9c6b2aca) and the three smoke tests ran on Claude Code **2.1.332**. Only the first logged canary attempt (canary-fdda71df, refused at login) ran on 2.1.269. The CLI probably updated around the user's re-login.
- **Effect.** The isolation evidence comes from a canary on the same version as every task run. No run was on a different version from another.
- **Reporting.** report/final_report.md now gives 2.1.332. Addendum 2 is left as written and corrected here.
