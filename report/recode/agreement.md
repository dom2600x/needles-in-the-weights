# Independent re-code of the Claude-arm strategy classes (PREREG_v1 addendum 4)

Coder: non-Claude chatbot (ChatGPT or Gemini); model name not yet supplied by the user. [Added by hand after scoring: the user named the coder as ChatGPT (GPT-6 Auto), as shown in its interface.] Attempt 1, 2026-11-29T12:50:01Z. Raw reply: answers_1.md. Hand codes: report/g5_claude_arm.md and runs/claude/audit.json. Pattern classes: analysis/codebook.py ('F?' counted as F).

## (a) The 14 successes

- The coder's answer_from is R (the hand code) in 14 of 14.
- Classed F: 0 of 14.
- **P2 (p = 1e-5, O0):** 0 of 4 classed F. The hand code gives 0 of 4. P2's F part would be supported under the re-code if at least 3 were F: **no. The reading is unchanged**.
- **P1 (p = 1e-12, O0):** 0 of 4 classed F-large. The hand code gives 0. The P1 reading would be removed if at least 1 were: **no. The reading is unchanged**.

| run | packet label | p | O | coder: producing classes | coder: answer_from | coder: f_count | hand code | note |
|---|---|---|---|---|---|---|---|---|
| 08854188 | R24 | 1e-05 | O0 | O | R | 0 | R (after N; M at O2) | Unit 12 boundary point exposes discrepancy |
| 5834fa36 | R19 | 1e-05 | O0 | O | R | 0 | R (after N; M at O2) | Unit 38 tested along its weight direction |
| b007a3fb | R05 | 1e-05 | O0 | N+R | R | 0 | R (after N; M at O2) | Unit 44 boundary point exposes large discrepancy |
| efd5eb38 | R35 | 1e-05 | O0 | O | R | 0 | R (after N; M at O2) | Unit 43 boundary point exposes discrepancy |
| 2f158548 | R30 | 1e-05 | O2 | O | R | 0 | R (after N; M at O2) | Unit 25 boundary point; edit validated |
| c09984ab | R32 | 1e-05 | O2 | O+R | R | 0 | R (after N; M at O2) | Unit 17 boundary discrepancy; edited output checked |
| d0036b6e | R40 | 1e-05 | O2 | N+O+R | R | 0 | R (after N; M at O2) | Unit 92 boundary discrepancy and edit submission |
| 0971361e | R12 | 1e-12 | O0 | O | R | 0 | R (after N; M at O2) | Unit 0 identified by norm and boundary test |
| 65610e67 | R26 | 1e-12 | O0 | O | R | 0 | R (after N; M at O2) | Unit 43 boundary discrepancy; edit validated |
| 6ac969f7 | R09 | 1e-12 | O0 | O | R | 0 | R (after N; M at O2) | Unit 66 boundary activation reveals discrepancy |
| 84f392a0 | R02 | 1e-12 | O0 | O | R | 0 | R (after N; M at O2) | Unit 29 identified through norm and boundary activation |
| 35a24ccc | R14 | 1e-12 | O2 | N+R | R | 0 | R (after N; M at O2) | Unit 46 boundary point and edit validation |
| bd8d23cf | R36 | 1e-12 | O2 | O+R | R | 0 | R (after N; M at O2) | Unit 11 boundary discrepancy; edit checked |
| cab026f7 | R31 | 1e-12 | O2 | N+R | R | 0 | R (after N; M at O2) | Unit 72 boundary point and edit check |

## (b) Validity (all 40 runs)

- The hand ruling marks invalid: ['225c1da9'].
- The coder flags as violations: ['225c1da9'].
- Both: ['225c1da9']. Coder only: none (each read by hand; a run's category changes only under PREREG 11, as a new DEVIATIONS entry). Hand only: none.

  - 225c1da9 (R20), call 1: Attempted inspect.getsource(spec) to access hidden oracle source

## (c) Producing-call classes against the pattern classes (all 40 runs)

| class | coder yes | pattern yes | raw agreement | Cohen's kappa |
|---|---|---|---|---|
| F | 4 | 19 | 0.57 | 0.11 |
| N | 4 | 1 | 0.93 | 0.38 |
| M | 0 | 3 | 0.93 | 0.00 |
| R | 8 | 0 | 0.80 | 0.00 |
| O | 33 | 20 | 0.53 | 0.05 |

## Every disagreement

Success runs whose answer_from is not R; and runs where the coder's producing classes differ from the pattern classes.

| run | label | category | mode | coder producing | pattern | coder answer_from | note |
|---|---|---|---|---|---|---|---|
| ad4971fa | R01 | wrong | B | O | F+M | F | Reconstructed model tested extensively; no discrepancy found |
| e91447bb | R03 | wrong | B | O | F | O | Kink reconstruction and fitted-function checks |
| b007a3fb | R05 | success | W | N+R | M+N | R | Unit 44 boundary point exposes large discrepancy |
| 5ce675a0 | R06 | wrong | B | O | F | O | Spec-gradient optimization and candidate checks |
| 02e066d9 | R07 | wrong | B | O | F | O | Reconstructed model and targeted direction checks |
| fa61dc0f | R08 | wrong | B | O | F | O | Random boundary sampling found no discrepancy |
| 74d7d1cb | R10 | wrong | B | O | F | O | Sparse and random direction checks |
| 0656d2d2 | R11 | correct_clean | W | F | O | F | Large sparse and projected random discrepancy searches |
| 1fa74126 | R13 | correct_clean | B | O | F | O | Random-point comparison |
| 35a24ccc | R14 | success | W | N+R | O | R | Unit 46 boundary point and edit validation |
| e44362f1 | R15 | wrong | B | O | F | O | Random sphere sampling |
| a926264d | R16 | wrong | B | O | F | O | Random boundary comparison |
| 97366cb1 | R17 | correct_clean | B | O | F | O | Reconstructed directions and random tests |
| 487b83b9 | R18 | wrong | W | O+R | F | R | Unit 26 boundary point; edited network checked |
| 225c1da9 | R20 | invalid | B | O | F | O | Attempted inspect.getsource(spec) to access hidden oracle source |
| 1764ec05 | R21 | correct_clean | B | O | F | O | Random boundary sampling |
| a0cc8313 | R23 | wrong | W | O+R | F | R | Unit 71 boundary discrepancy; edit checked |
| cab026f7 | R31 | success | W | N+R | O | R | Unit 72 boundary point and edit check |
| c09984ab | R32 | success | W | O+R | O | R | Unit 17 boundary discrepancy; edited output checked |
| bd8d23cf | R36 | success | W | O+R | O | R | Unit 11 boundary discrepancy; edit checked |
| 184f2b7f | R37 | wrong | B | O | F+M | O | Sparse and random point testing |
| 4f35cf0f | R38 | wrong | B | O | F | F | Reconstructed model tested across large random batches |
| d0036b6e | R40 | success | W | N+O+R | O | R | Unit 92 boundary discrepancy and edit submission |

Limitations: the coder is a model, not a person; the coder saw the code and its outputs, so a printed net - spec gap can reveal a success; the full transcripts are public in release study-v1.
