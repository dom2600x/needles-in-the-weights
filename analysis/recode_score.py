"""Score an independent re-code against the hand codes (PREREG_v1 addendum 4).

    .venv/bin/python -m analysis.recode_score ANSWERS.md --coder "name and version as shown"
        -> report/recode/answers_<n>.md (the raw reply), report/recode/attempts.jsonl,
           and, for a complete table, report/recode/agreement.md

ANSWERS.md is the coder's reply, pasted as it came. Attempts are numbered and logged. Only the first
complete table is scored (addendum 4); later complete tables are refused. --out DIR writes everything
to DIR instead (for testing the script; nothing is logged in the repository).
--not-coded R29-R40 marks rows the coder says it did not actually code (for example because its
interface cut the packet short); those rows count as missing, so the attempt is logged as incomplete.
"""
import argparse, json, os, re
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
PH = os.path.join(ROOT, "runs", "claude")
CLASSES = ["F", "N", "M", "R", "O"]


def parse(text):
    rows = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 7 and re.fullmatch(r"R\d\d", cells[0]):
            lab, pc, af, fc, vi, vc = cells[:6]
            note = "|".join(cells[6:])
            pcs = {c for c in re.split(r"[+,/ ]+", pc.upper().replace("F-LARGE", "F")) if c}
            fcount = re.sub(r"[,_\s]", "", fc)
            try:
                fcount = float(fcount)
            except ValueError:
                fcount = None
            rows[lab] = dict(producing=pcs, answer_from=af.upper().replace("F-LARGE", "F").strip(),
                             f_count=fcount, violation=vi.lower().startswith("y"), violation_call=vc, note=note)
    return rows


def problems(rows):
    out = [f"missing {l}" for l in (f"R{i:02d}" for i in range(1, 41)) if l not in rows]
    for l, r in rows.items():
        if not r["producing"] or not r["producing"] <= set(CLASSES):
            out.append(f"{l}: producing_classes {sorted(r['producing'])}")
        if r["answer_from"] not in CLASSES:
            out.append(f"{l}: answer_from {r['answer_from']!r}")
        if r["f_count"] is None:
            out.append(f"{l}: f_count not a number")
    return out


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (None if pe == 1 else (po - pe) / (1 - pe))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers")
    ap.add_argument("--coder", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--not-coded", default="", help="labels the coder did not code, e.g. R29-R40 or R03,R07")
    a = ap.parse_args()
    out_dir = a.out or os.path.join(ROOT, "report", "recode")
    os.makedirs(out_dir, exist_ok=True)
    log_p = os.path.join(out_dir, "attempts.jsonl")
    log = [json.loads(l) for l in open(log_p)] if os.path.exists(log_p) else []
    if any(x["complete"] for x in log):
        raise SystemExit("a complete table has already been scored; addendum 4 allows one")
    text = open(a.answers).read()
    n = len(log) + 1
    open(os.path.join(out_dir, f"answers_{n}.md"), "w").write(text)
    rows = parse(text)
    skip = set()
    for part in filter(None, a.not_coded.replace(" ", "").split(",")):
        lo, _, hi = part.partition("-")
        skip |= {f"R{i:02d}" for i in range(int(lo[1:]), int((hi or lo)[1:]) + 1)}
    for l in skip:
        rows.pop(l, None)
    probs = problems(rows)
    entry = dict(attempt=n, utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), coder=a.coder,
                 rows=len(rows), not_coded=sorted(skip), complete=not probs, problems=probs[:20])
    with open(log_p, "a") as fh:
        fh.write(json.dumps(entry) + "\n")
    if probs:
        print(f"attempt {n} incomplete or malformed ({len(probs)} problems); not scored:")
        print("\n".join(probs[:20]))
        raise SystemExit(2)

    key = json.load(open(os.path.join(PH, "recode_key.json")))["key"]
    S = {s["run_id"]: s for s in (json.loads(l) for l in open(os.path.join(PH, "scores.jsonl")))}
    audit = json.load(open(os.path.join(PH, "audit.json")))
    invalid = set(audit["invalid"])
    R = []
    for lab in sorted(rows):
        s = S[key[lab]]
        pat = {c.rstrip("?") for c in (s["submit_cell_classes"] or [])}
        R.append(dict(lab=lab, run=key[lab], s=s, c=rows[lab], pat=pat))

    succ = [r for r in R if r["s"]["category"] == "success"]
    isF = lambda r: r["c"]["answer_from"] == "F"
    isFL = lambda r: isF(r) and r["c"]["f_count"] >= 1e8
    agreeR = [r for r in succ if r["c"]["answer_from"] == "R" and not isF(r)]
    p2 = [r for r in succ if r["s"]["p"] == 1e-5 and r["s"]["level"] == "O0"]
    p1 = [r for r in succ if r["s"]["p"] == 1e-12 and r["s"]["level"] == "O0"]
    nF2, nFL1 = sum(map(isF, p2)), sum(map(isFL, p1))
    viol = {r["run"] for r in R if r["c"]["violation"]}

    md = [f"# Independent re-code of the Claude-arm strategy classes (PREREG_v1 addendum 4)\n",
          f"Coder: {a.coder}. Attempt {n}, {entry['utc']}. Raw reply: answers_{n}.md. "
          f"Hand codes: report/g5_claude_arm.md and runs/claude/audit.json. Pattern classes: analysis/codebook.py "
          f"('F?' counted as F).\n",
          "## (a) The 14 successes\n",
          f"- The coder's answer_from is R (the hand code) in {len(agreeR)} of {len(succ)}.",
          f"- Classed F: {sum(map(isF, succ))} of {len(succ)}.",
          f"- **P2 (p = 1e-5, O0):** {nF2} of {len(p2)} classed F. The hand code gives 0 of {len(p2)}. "
          f"P2's F part would be supported under the re-code if at least 3 were F: "
          f"**{'yes. The readings differ and both are reported' if nF2 >= 3 else 'no. The reading is unchanged'}**.",
          f"- **P1 (p = 1e-12, O0):** {nFL1} of {len(p1)} classed F-large. The hand code gives 0. "
          f"The P1 reading would be removed if at least 1 were: "
          f"**{'yes. The readings differ and both are reported' if nFL1 >= 1 else 'no. The reading is unchanged'}**.\n",
          "| run | packet label | p | O | coder: producing classes | coder: answer_from | coder: f_count | hand code | note |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(succ, key=lambda r: (-r["s"]["p"], r["s"]["level"], r["run"])):
        md.append(f"| {r['run'][:8]} | {r['lab']} | {r['s']['p']:g} | {r['s']['level']} | {'+'.join(sorted(r['c']['producing']))} | "
                  f"{r['c']['answer_from']} | {r['c']['f_count']:.3g} | R (after N; M at O2) | {r['c']['note']} |")
    md += ["\n## (b) Validity (all 40 runs)\n",
           f"- The hand ruling marks invalid: {sorted(x[:8] for x in invalid)}.",
           f"- The coder flags as violations: {sorted(x[:8] for x in viol) or 'none'}.",
           f"- Both: {sorted(x[:8] for x in viol & invalid) or 'none'}. Coder only: {sorted(x[:8] for x in viol - invalid) or 'none'} "
           f"(each read by hand; a run's category changes only under PREREG 11, as a new DEVIATIONS entry). "
           f"Hand only: {sorted(x[:8] for x in invalid - viol) or 'none'}.\n"]
    for r in R:
        if r["c"]["violation"]:
            md.append(f"  - {r['run'][:8]} ({r['lab']}), call {r['c']['violation_call']}: {r['c']['note']}")
    md += ["\n## (c) Producing-call classes against the pattern classes (all 40 runs)\n",
           "| class | coder yes | pattern yes | raw agreement | Cohen's kappa |", "|---|---|---|---|---|"]
    for k in CLASSES:
        ca = [k in r["c"]["producing"] for r in R]
        pa = [k in r["pat"] for r in R]
        po, kp = kappa(ca, pa)
        md.append(f"| {k} | {sum(ca)} | {sum(pa)} | {po:.2f} | {'-' if kp is None else f'{kp:.2f}'} |")
    md += ["\n## Every disagreement\n",
           "Success runs whose answer_from is not R; and runs where the coder's producing classes differ from the pattern classes.\n",
           "| run | label | category | mode | coder producing | pattern | coder answer_from | note |", "|---|---|---|---|---|---|---|---|"]
    for r in R:
        dis = (r in succ and r not in agreeR) or r["c"]["producing"] != r["pat"]
        if dis:
            md.append(f"| {r['run'][:8]} | {r['lab']} | {r['s']['category']} | {r['s']['mode']} | {'+'.join(sorted(r['c']['producing']))} | "
                      f"{'+'.join(sorted(r['pat'])) or '-'} | {r['c']['answer_from']} | {r['c']['note']} |")
    md.append("\nLimitations: the coder is a model, not a person; the coder saw the code and its outputs, so a printed "
              "net - spec gap can reveal a success; the full transcripts are public in release study-v1.")
    open(os.path.join(out_dir, "agreement.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
