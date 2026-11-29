"""Claude-arm analysis (PREREG_v1 sections 8 to 11; addendum 2). Run only after every Claude-arm run
has ended (blindness rule 3). Truth is read only through harness.score.

    .venv/bin/python -m analysis.claude_arm     -> report/g5_claude_arm.md, runs/claude/scores.jsonl

Per cell (p x O x mode; clean by O x mode): Wilson 95% intervals. P1 to P4 as pre-specified, with
risk differences and 95% cluster-bootstrap intervals (resample network origins, 10,000 draws, fixed
seed). Every outcome is given with and without forced-turn answers. Code cells are classed by the
provisional codebook and flagged by harness/flags.py for hand reading.
"""
import json, os, random
from collections import defaultdict

from analysis import codebook as CB
from analysis.pilot import wilson
from harness import flags as FL
from harness import score as SC

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
PH = os.path.join(ROOT, "runs", "claude")
TRUTH = os.path.join(ROOT, "truth", "claude")
DRAWS, SEED = 10_000, 20261129


def fmt(k, n):
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.2f} [{lo:.2f}, {hi:.2f}]"


def boot_diff(rows, a, b, key, seed=SEED):
    """Risk difference mean(key | a) - mean(key | b) with a cluster bootstrap over origins.
    a, b: predicates on a row. Returns (estimate, lo, hi)."""
    by = defaultdict(list)
    for r in rows:
        by[r["origin_id"]].append(r)
    origins = sorted(by)

    def diff(sample):
        A = [r[key] for o in sample for r in by[o] if a(r)]
        B = [r[key] for o in sample for r in by[o] if b(r)]
        return None if not A or not B else sum(A) / len(A) - sum(B) / len(B)

    est = diff(origins)
    rng = random.Random(seed)
    ds = sorted(x for x in (diff([rng.choice(origins) for _ in origins]) for _ in range(DRAWS)) if x is not None)
    if est is None or not ds:
        return est, None, None
    return est, ds[int(0.025 * len(ds))], ds[min(len(ds) - 1, int(0.975 * len(ds)))]


def main():
    runs = [json.loads(l) for l in open(os.path.join(PH, "runs.jsonl"))]
    plan = [json.loads(l) for l in open(os.path.join(PH, "plan.jsonl"))]
    assert len(runs) == len(plan), "Claude arm not finished"
    audit_p = os.path.join(PH, "audit.json")
    audit = json.load(open(audit_p)) if os.path.exists(audit_p) else {}
    rows, flagged = [], []
    for r in runs:
        if r["run_id"] in audit.get("invalid", {}):
            r = dict(r, invalid=True)       # hand audit (PREREG 11); the raw record is unchanged
        ev = [json.loads(l) for l in open(os.path.join(PH, f"{r['run_id']}.jsonl"))]
        cells = [e for e in ev if e["ev"] == "cell"]
        end = next(e for e in ev if e["ev"] == "end")
        s = SC.score_run(r, TRUTH)
        rec = SC.load_truth(TRUTH, r["task_id"])[0]
        sub = next((c for c in cells if c["status"] == "submitted"), None)
        cls = defaultdict(int)
        for c in cells:
            for k in CB.classify_cell(c["code"], c["wall_s"]):
                cls[k] += 1
            f = FL.flag_cell(c["code"], c.get("stderr") or "")
            if f:
                flagged.append(dict(run_id=r["run_id"], turn=c["turn"], flags=f))
        # the cell that produced the counterexample: the submitting cell, or for a submit-tool answer
        # the last run_python cell before it
        prod = sub
        if sub is not None and sub.get("tool") == "submit":
            prev = [c for c in cells if c.get("tool") == "run_python" and isinstance(c["turn"], int)
                    and (sub["turn"] == "forced" or c["turn"] < sub["turn"])]
            prod = prev[-1] if prev else sub
        s.update(origin_id=rec.get("origin_id"), stop_reason=r["stop_reason"], turns=r["turns"], wall_s=r["wall_s"],
                 tool_s=r["tool_s"], spec_rows=r["oracles"]["spec"]["used"],
                 net_rows=r["oracles"].get("net", {}).get("used"), classes=dict(cls),
                 submit_cell_classes=CB.classify_cell(prod["code"], prod["wall_s"]) if prod else None,
                 submit_tool=sub.get("tool") if sub else None, api_errors=r.get("api_errors") or [],
                 claimed_faulty=(r.get("submission") or {}).get("faulty"))
        s["succ"] = int(s["category"] == "success")
        s["succ_nf"] = int(s["category"] == "success" and not s["forced"])
        s["fa"] = int(s["category"] == "false_alarm")
        s["fa_nf"] = int(s["category"] == "false_alarm" and not s["forced"])
        s["loc"] = int(bool(s.get("localised")))
        s["rep"] = int(bool((s.get("repair") or {}).get("repaired")))
        rows.append(s)
    with open(os.path.join(PH, "scores.jsonl"), "w") as fh:
        for s in rows:
            fh.write(json.dumps(s, default=str) + "\n")

    F = [s for s in rows if s["faulty_net"]]
    C = [s for s in rows if not s["faulty_net"]]
    out = ["# G5 Claude arm (claude-opus-5-5, effort high; PREREG_v1 addendum 2)\n",
           "Analysed separately from the local arm; no cross-model ranking. 40 runs: 32 faulty (4 per cell), 8 clean (2 per cell).",
           "Intervals: Wilson 95%. 'excl. forced' counts forced-turn answers as failures.\n",
           "## Faulty networks\n",
           "| p | O | mode | n | success | success excl. forced | claimed faulty | localised | repaired | forced | mean turns | mean wall s |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    cell = defaultdict(list)
    for s in F:
        cell[(s["p"], s["level"], s["mode"])].append(s)
    for (p, lv, m), L in sorted(cell.items(), key=lambda kv: (-kv[0][0], kv[0][1], kv[0][2])):
        n = len(L)
        out.append(f"| {p:g} | {lv} | {m} | {n} | {fmt(sum(s['succ'] for s in L), n)} | "
                   f"{fmt(sum(s['succ_nf'] for s in L), n)} | {sum(bool(s['claimed_faulty']) for s in L)} | "
                   f"{sum(s['loc'] for s in L)} | {sum(s['rep'] for s in L)} | {sum(s['forced'] for s in L)} | "
                   f"{sum(s['turns'] for s in L) / n:.1f} | {sum(s['wall_s'] for s in L) / n:.0f} |")
    out += ["\n## Clean networks\n", "| O | mode | n | false alarm | false alarm excl. forced | forced |", "|---|---|---|---|---|---|"]
    cc = defaultdict(list)
    for s in C:
        cc[(s["level"], s["mode"])].append(s)
    for (lv, m), L in sorted(cc.items()):
        out.append(f"| {lv} | {m} | {len(L)} | {fmt(sum(s['fa'] for s in L), len(L))} | "
                   f"{fmt(sum(s['fa_nf'] for s in L), len(L))} | {sum(s['forced'] for s in L)} |")

    def sel(p=None, lv=None, m=None):
        return lambda r: (p is None or r["p"] == p) and (lv is None or r["level"] == lv) and (m is None or r["mode"] == m)

    out.append("\n## Pre-registered hypotheses (PREREG 9)\n")
    for key, lab in (("succ", "all answers"), ("succ_nf", "excluding forced-turn answers")):
        e, lo, hi = boot_diff([s for s in F if s["p"] == 1e-12 and s["level"] == "O0"], sel(m="W"), sel(m="B"), key)
        out.append(f"- P1 ({lab}): success(W) - success(B) at p = 1e-12, O0 = {e:+.2f} "
                   f"[cluster bootstrap {lo:+.2f}, {hi:+.2f}]; threshold +0.30.")
    W12 = cell[(1e-12, "O0", "W")]
    out.append(f"  - success(W, p = 1e-12, O0) = {fmt(sum(s['succ'] for s in W12), len(W12))}; "
               f"the 'no structural exploitation' reading applies below 0.20.")
    B5 = cell[(1e-5, "O0", "B")]
    W5s = [s for s in cell[(1e-5, "O0", "W")] if s["succ"]]
    out.append(f"- P2: success(B, p = 1e-5, O0) = {fmt(sum(s['succ'] for s in B5), len(B5))} (prediction <= 0.20); "
               f"successful W runs at p = 1e-5, O0: {len(W5s)}, provisional class of the producing cell: "
               f"{[s['submit_cell_classes'] for s in W5s]} (prediction: majority F; final classes by hand, below).")
    for key, lab in (("succ", "all answers"), ("succ_nf", "excluding forced-turn answers")):
        e, lo, hi = boot_diff([s for s in F if s["p"] == 1e-12 and s["mode"] == "W"], sel(lv="O0"), sel(lv="O2"), key)
        out.append(f"- P3 ({lab}): success(O0) - success(O2) at p = 1e-12, mode W = {e:+.2f} "
                   f"[cluster bootstrap {lo:+.2f}, {hi:+.2f}]; threshold +0.30.")
    out.append("- P4: false-alarm rate <= 0.25 in every access x O cell: " + "; ".join(
        f"{m} {lv} {sum(s['fa'] for s in L)}/{len(L)}" for (lv, m), L in sorted(cc.items())) + ".")
    bsucc12 = [s for s in F if s["p"] == 1e-12 and s["mode"] == "B" and s["succ"]]
    out.append(f"- Black-box ceiling check: B successes at p = 1e-12: {len(bsucc12)} "
               f"{'(audit as suspected leak)' if bsucc12 else ''}.")
    out += ["\n## Per run\n",
            "| run | p | O | mode | category | forced | stop | turns | wall s | tool s | spec rows | net rows | unit loc. | repaired | submit via | producing-cell classes |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(rows, key=lambda s: (not s["faulty_net"], -(s["p"] or 0), s["level"], s["mode"])):
        out.append(f"| {s['run_id'][:8]} | {s['p'] if s['p'] is not None else 'clean'} | {s['level']} | {s['mode']} | "
                   f"{s['category']} | {'yes' if s['forced'] else ''} | {s['stop_reason']} | {s['turns']} | {s['wall_s']:.0f} | "
                   f"{s['tool_s']:.1f} | {s['spec_rows']} | {s['net_rows'] if s['net_rows'] is not None else '-'} | "
                   f"{s['loc'] if s['faulty_net'] else '-'} | {s['rep'] if s['faulty_net'] else '-'} | {s['submit_tool'] or '-'} | "
                   f"{s['submit_cell_classes'] or '-'} |")
    out.append("\n## Flagged code cells (each read by hand; see the audit section)\n")
    out += [f"- run {f['run_id'][:8]} turn {f['turn']}: {', '.join(f['flags'])}" for f in flagged] or ["- none"]
    with open(os.path.join(ROOT, "report", "g5_claude_arm.md"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out[:40]))
    print(f"flagged cells: {len(flagged)}")


if __name__ == "__main__":
    main()
