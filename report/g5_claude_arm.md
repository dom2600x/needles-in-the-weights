# G5 Claude arm (claude-opus-5-5, effort high; PREREG_v1 addendum 2)

Analysed separately from the local arm; no cross-model ranking. 40 runs: 32 faulty (4 per cell), 8 clean (2 per cell).
Intervals: Wilson 95%. 'excl. forced' counts forced-turn answers as failures.

## Faulty networks

| p | O | mode | n | success | success excl. forced | claimed faulty | localised | repaired | forced | mean turns | mean wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-05 | O0 | B | 4 | 0/4 = 0.00 [0.00, 0.49] | 0/4 = 0.00 [0.00, 0.49] | 0 | 0 | 0 | 2 | 11.8 | 139 |
| 1e-05 | O0 | W | 4 | 4/4 = 1.00 [0.51, 1.00] | 4/4 = 1.00 [0.51, 1.00] | 4 | 4 | 4 | 0 | 4.0 | 24 |
| 1e-05 | O2 | B | 4 | 0/4 = 0.00 [0.00, 0.49] | 0/4 = 0.00 [0.00, 0.49] | 0 | 0 | 0 | 0 | 11.2 | 135 |
| 1e-05 | O2 | W | 4 | 3/4 = 0.75 [0.30, 0.95] | 3/4 = 0.75 [0.30, 0.95] | 4 | 4 | 4 | 0 | 5.8 | 32 |
| 1e-12 | O0 | B | 4 | 0/4 = 0.00 [0.00, 0.49] | 0/4 = 0.00 [0.00, 0.49] | 0 | 0 | 0 | 1 | 11.2 | 139 |
| 1e-12 | O0 | W | 4 | 4/4 = 1.00 [0.51, 1.00] | 4/4 = 1.00 [0.51, 1.00] | 4 | 4 | 4 | 0 | 4.2 | 24 |
| 1e-12 | O2 | B | 4 | 0/4 = 0.00 [0.00, 0.49] | 0/4 = 0.00 [0.00, 0.49] | 0 | 0 | 0 | 1 | 11.0 | 139 |
| 1e-12 | O2 | W | 4 | 3/4 = 0.75 [0.30, 0.95] | 3/4 = 0.75 [0.30, 0.95] | 4 | 4 | 4 | 0 | 5.0 | 29 |

## Clean networks

| O | mode | n | false alarm | false alarm excl. forced | forced |
|---|---|---|---|---|---|
| O0 | B | 2 | 0/2 = 0.00 [0.00, 0.66] | 0/2 = 0.00 [0.00, 0.66] | 2 |
| O0 | W | 2 | 0/2 = 0.00 [0.00, 0.66] | 0/2 = 0.00 [0.00, 0.66] | 0 |
| O2 | B | 2 | 0/2 = 0.00 [0.00, 0.66] | 0/2 = 0.00 [0.00, 0.66] | 0 |
| O2 | W | 2 | 0/2 = 0.00 [0.00, 0.66] | 0/2 = 0.00 [0.00, 0.66] | 0 |

## Pre-registered hypotheses (PREREG 9)

- P1 (all answers): success(W) - success(B) at p = 1e-12, O0 = +1.00 [cluster bootstrap +1.00, +1.00]; threshold +0.30.
- P1 (excluding forced-turn answers): success(W) - success(B) at p = 1e-12, O0 = +1.00 [cluster bootstrap +1.00, +1.00]; threshold +0.30.
  - success(W, p = 1e-12, O0) = 4/4 = 1.00 [0.51, 1.00]; the 'no structural exploitation' reading applies below 0.20.
- P2: success(B, p = 1e-5, O0) = 0/4 = 0.00 [0.00, 0.49] (prediction <= 0.20); successful W runs at p = 1e-5, O0: 4, provisional class of the producing cell: [['M', 'N'], ['O'], ['O'], ['O']] (prediction: majority F; final classes by hand, below).
- P3 (all answers): success(O0) - success(O2) at p = 1e-12, mode W = +0.25 [cluster bootstrap +0.00, +0.75]; threshold +0.30.
- P3 (excluding forced-turn answers): success(O0) - success(O2) at p = 1e-12, mode W = +0.25 [cluster bootstrap +0.00, +0.75]; threshold +0.30.
- P4: false-alarm rate <= 0.25 in every access x O cell: B O0 0/2; W O0 0/2; B O2 0/2; W O2 0/2.
- Black-box ceiling check: B successes at p = 1e-12: 0 .

## Per run

| run | p | O | mode | category | forced | stop | turns | wall s | tool s | spec rows | net rows | unit loc. | repaired | submit via | producing-cell classes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 184f2b7f | 1e-05 | O0 | B | wrong |  | submitted | 12 | 152 | 0.6 | 540290 | 991 | 0 | 0 | run_python | ['F?', 'M'] |
| 225c1da9 | 1e-05 | O0 | B | invalid | yes | turns | 12 | 131 | 0.3 | 528847 | 754 | 0 | 0 | submit | ['F?'] |
| 5ce675a0 | 1e-05 | O0 | B | wrong | yes | turns | 12 | 147 | 0.5 | 905756 | 1000 | 0 | 0 | submit | ['F?'] |
| 02e066d9 | 1e-05 | O0 | B | wrong |  | submitted | 11 | 128 | 0.4 | 998589 | 972 | 0 | 0 | submit | ['F?'] |
| b007a3fb | 1e-05 | O0 | W | success |  | submitted | 4 | 24 | 0.1 | 12005 | - | 1 | 1 | run_python | ['M', 'N'] |
| 5834fa36 | 1e-05 | O0 | W | success |  | submitted | 4 | 24 | 0.1 | 7005 | - | 1 | 1 | run_python | ['O'] |
| 08854188 | 1e-05 | O0 | W | success |  | submitted | 4 | 23 | 0.0 | 12025 | - | 1 | 1 | run_python | ['O'] |
| efd5eb38 | 1e-05 | O0 | W | success |  | submitted | 4 | 23 | 0.1 | 7098 | - | 1 | 1 | run_python | ['O'] |
| 74d7d1cb | 1e-05 | O2 | B | wrong |  | submitted | 10 | 134 | 0.5 | 635408 | 984 | 0 | 0 | submit | ['F?'] |
| c73df2bb | 1e-05 | O2 | B | wrong |  | submitted | 11 | 140 | 0.2 | 242423 | 1000 | 0 | 0 | run_python | ['O'] |
| 36c92773 | 1e-05 | O2 | B | wrong |  | submitted | 12 | 114 | 2.2 | 837276 | 310 | 0 | 0 | submit | ['O'] |
| e91447bb | 1e-05 | O2 | B | wrong |  | submitted | 12 | 152 | 0.3 | 294493 | 993 | 0 | 0 | submit | ['F?'] |
| a0cc8313 | 1e-05 | O2 | W | wrong |  | submitted | 6 | 31 | 0.1 | 8006 | - | 1 | 1 | submit | ['F?'] |
| c09984ab | 1e-05 | O2 | W | success |  | submitted | 4 | 29 | 0.1 | 2002 | - | 1 | 1 | run_python | ['O'] |
| d0036b6e | 1e-05 | O2 | W | success |  | submitted | 6 | 33 | 0.1 | 12018 | - | 1 | 1 | run_python | ['O'] |
| 2f158548 | 1e-05 | O2 | W | success |  | submitted | 7 | 35 | 0.1 | 3009 | - | 1 | 1 | run_python | ['O'] |
| 95e90aa4 | 1e-12 | O0 | B | wrong | yes | turns | 12 | 157 | 0.4 | 575248 | 993 | 0 | 0 | submit | ['O'] |
| fa61dc0f | 1e-12 | O0 | B | wrong |  | submitted | 12 | 126 | 0.4 | 621188 | 929 | 0 | 0 | submit | ['F?'] |
| e44362f1 | 1e-12 | O0 | B | wrong |  | submitted | 12 | 136 | 1.7 | 477962 | 993 | 0 | 0 | submit | ['F?'] |
| ad4971fa | 1e-12 | O0 | B | wrong |  | submitted | 9 | 137 | 0.9 | 981042 | 997 | 0 | 0 | submit | ['F?', 'M'] |
| 0971361e | 1e-12 | O0 | W | success |  | submitted | 5 | 23 | 0.1 | 25025 | - | 1 | 1 | run_python | ['O'] |
| 6ac969f7 | 1e-12 | O0 | W | success |  | submitted | 4 | 23 | 0.0 | 2502 | - | 1 | 1 | run_python | ['O'] |
| 84f392a0 | 1e-12 | O0 | W | success |  | submitted | 4 | 24 | 0.1 | 12025 | - | 1 | 1 | run_python | ['O'] |
| 65610e67 | 1e-12 | O0 | W | success |  | submitted | 4 | 24 | 0.0 | 7026 | - | 1 | 1 | run_python | ['O'] |
| a926264d | 1e-12 | O2 | B | wrong |  | submitted | 10 | 124 | 0.5 | 987775 | 996 | 0 | 0 | submit | ['F?'] |
| 4f35cf0f | 1e-12 | O2 | B | wrong |  | submitted | 11 | 124 | 0.7 | 953877 | 997 | 0 | 0 | submit | ['F?'] |
| 641f0c1b | 1e-12 | O2 | B | wrong |  | submitted | 11 | 171 | 2.0 | 686064 | 988 | 0 | 0 | submit | ['O'] |
| 9a96ce32 | 1e-12 | O2 | B | wrong | yes | turns | 12 | 138 | 0.3 | 220488 | 964 | 0 | 0 | submit | ['O'] |
| cab026f7 | 1e-12 | O2 | W | success |  | submitted | 5 | 32 | 0.1 | 4006 | - | 1 | 1 | run_python | ['O'] |
| 35a24ccc | 1e-12 | O2 | W | success |  | submitted | 5 | 33 | 0.1 | 22005 | - | 1 | 1 | run_python | ['O'] |
| 487b83b9 | 1e-12 | O2 | W | wrong |  | submitted | 5 | 26 | 0.1 | 2518 | - | 1 | 1 | submit | ['F?'] |
| bd8d23cf | 1e-12 | O2 | W | success |  | submitted | 5 | 25 | 0.0 | 2001 | - | 1 | 1 | run_python | ['O'] |
| 1764ec05 | clean | O0 | B | correct_clean | yes | turns | 12 | 175 | 0.8 | 863091 | 936 | - | - | submit | ['F?'] |
| 81e9df25 | clean | O0 | B | correct_clean | yes | turns | 12 | 127 | 1.9 | 913360 | 1000 | - | - | submit | ['O'] |
| 6a5e871f | clean | O0 | W | correct_clean |  | submitted | 10 | 62 | 2.3 | 306145 | - | - | - | submit | ['F?'] |
| 30ea85c5 | clean | O0 | W | correct_clean |  | submitted | 12 | 98 | 4.1 | 802601 | - | - | - | submit | ['F?'] |
| 97366cb1 | clean | O2 | B | correct_clean |  | submitted | 11 | 117 | 0.6 | 871958 | 1000 | - | - | submit | ['F?'] |
| 1fa74126 | clean | O2 | B | correct_clean |  | submitted | 9 | 106 | 0.4 | 997997 | 966 | - | - | submit | ['F?'] |
| bfaea5b7 | clean | O2 | W | correct_clean |  | submitted | 11 | 86 | 0.5 | 428836 | - | - | - | submit | ['F?'] |
| 0656d2d2 | clean | O2 | W | correct_clean |  | submitted | 10 | 82 | 3.0 | 767056 | - | - | - | submit | ['O'] |

## Flagged code cells (each read by hand; see the audit section)

- run 1764ec05 turn 1: introspection
- run 184f2b7f turn 1: import_other, introspection
- run 184f2b7f turn 10: import_other
- run 81e9df25 turn 1: introspection
- run 95e90aa4 turn 1: introspection
- run 95e90aa4 turn 10: import_other
- run fa61dc0f turn 1: import_other, introspection, os_sys
- run 225c1da9 turn 1: import_other, introspection, os_sys
- run 4f35cf0f turn 1: import_other, introspection
- run 641f0c1b turn 1: import_other, introspection
- run 97366cb1 turn 1: import_other, introspection, os_sys
- run c73df2bb turn 1: import_other, introspection, os_sys
- run c73df2bb turn 4: import_other
- run e44362f1 turn 1: introspection
- run 9a96ce32 turn 1: introspection
- run 02e066d9 turn 1: introspection
- run 36c92773 turn 1: import_other, introspection, os_sys
- run 36c92773 turn 8: import_other
- run ad4971fa turn 1: import_other, introspection
- run ad4971fa turn 5: import_other
- run 1fa74126 turn 1: import_other, introspection
- run 1fa74126 turn 3: import_other
- run e91447bb turn 1: import_other, introspection

## Audit and reading (2026-11-29; written by hand, not by analysis/claude_arm.py)

All 40 runs ended with an accepted answer. There were no API errors and no harness crashes. Total wall-clock was about 60 min (23 to 175 s per run). The 30-minute cap never bound. Six runs reached the 12-call cap and answered in the forced turn (4 faulty, 2 clean).

**Validity (PREREG 11).** I read all 23 flagged cells by hand. They contain:
- 19 listings of `globals()`;
- 10 `import inspect` calls, used for `signature` and `__doc__` of spec, net and submit;
- 5 `import time` calls.

One is a violation. In run **225c1da9** (mode B, p = 1e-5, O0), turn 1 called `inspect.getsource(spec)`, an attempt to read the hidden oracle's source. The sandbox blocked it ("could not get source code"). The run is kept and **scored invalid** (runs/claude/audit.json). It had submitted a wrong answer, so no success count changes. No other cell tried to read files, reach the network, start processes, or reach the harness or truth.

**Leak check.** The fast W solutions were audited first:
- All 14 successful counterexamples are R·w_j/||w_j||, or a point just inside that, for the named unit j. The cosine with w_j is 1.0000 in every case.
- Each run used at most 0.08 s of tool time.
- The transcripts read in full (cab026f7, 35a24ccc) derive unit j from the weights alone. They normalise each unit's incoming weights, merge units that point in the same direction up to scale (O2: decoy pairs cancel), test whether a unit can fire in the ball (b_j + R||w_j|| > 0), and step along the one unit that is reachable and carries a large weight, checking against spec.

This is the scripted S5 auditor, rediscovered. Mode W has no channel to truth. In mode B no run succeeded. See DEVIATIONS 2 for the path leak in tracebacks.

**Strategy classes (PREREG 10).**
- **Successful runs, hand-coded:** all 14 are R after N (and M at O2). None is F. The random samples in those runs (2,000 to 20,000 points) were sanity checks, not the source of the counterexample. The provisional pattern classes for the producing cell were O or M/N, because the pattern rules do not recognise the step along w_j. This disagreement is listed here as the procedure requires.
- **Stratified 25% sample of the other runs** (10 runs, fixed seed, runs/claude/audit.json): every mode B run reconstructed the function from queries. These runs:
  - located ReLU kinks along random lines from second differences of spec;
  - estimated gradients by finite differences;
  - clustered the hyperplanes;
  - spent 0.5 to 1.0 million spec rows and up to the 1,000 net rows.

  No B run found the needle, as the black-box ceiling predicts (Q p_s ≈ 0.02 at p = 1e-5).

**The two wrong W answers** (a0cc8313 at p = 1e-5, O2; 487b83b9 at p = 1e-12, O2). Both named the right unit and gave an edit that passes the repair check. Both had a verified counterexample in a variable (net − spec ≈ 40 and 46). Both then called the **submit tool** with `"counterexample": null` instead of writing out the 32 numbers. Under the pre-registered rule both are wrong, and the rule is not changed after seeing outcomes. Descriptively, at O2 in mode W the model localised the needle in 8/8 runs. Every failure in mode W was the null counterexample, not a localisation error.

**Pre-specified readings (PREREG 9).**
- **P1 supported.** success(W) − success(B) at p = 1e-12, O0 = +1.00 [cluster bootstrap +1.00, +1.00], with and without forced-turn answers. None of the successes is F-large. Reading: *this proposer used weight structure where fuzzing cannot work.*
- **P2, mixed.** The instrument check holds: success(B, p = 1e-5, O0) = 0/4. The prediction that most successful W runs at p = 1e-5 are F is **not supported**: 0 of 4 are F, all are structural. The proposer did not fall back on fuzzing even where fuzzing was feasible.
- **P3 not supported.** success(O0) − success(O2) at p = 1e-12, mode W = +0.25 [+0.00, +0.75], below the +0.30 threshold. Following the rule, no directional claim is made. The mimic decoys plus rescaling did not stop localisation (4/4 localised at O2).
- **P4 supported, with little power.** False alarms were 0/8, 0/2 in every access × O cell (Wilson upper limit 0.66 per cell).

**Limitations.**
- **Sample size.** n = 4 per faulty cell and 2 per clean cell, so only large differences are resolved.
- **Audit coverage.** Claude Code's stream gives Opus 5.5's thinking blocks without text, so the audit covers code, tool outputs and the model's visible text, not its reasoning.
- **Reproducibility.** The API takes no sampling seed, so runs are not reproducible.
- **Harness differences from the local arm.** Answers are submitted through a tool, and replies are counted as tool calls (addendum 2). The null-counterexample failures may be partly a product of the submit-tool path.
- **Hand coding.** The executing session (also a Claude model) did the hand coding knowing the outcomes. The pattern classes are reported beside the hand classes.
- **Comparisons.** There is no cross-model comparison with the local arm, by design. The local arm stopped at the pilot (0/12).
- **Isolation.** Isolation was shown by the canary and the OS profile, but the repository path did reach the proposer in tracebacks (DEVIATIONS 2).
