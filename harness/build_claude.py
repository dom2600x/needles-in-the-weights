"""Build the Claude-arm tasks and run plan (PREREG_v1 section 4, "Optional Claude arm"; addendum 2).

    .venv/bin/python -m harness.build_claude

Same cells as the local confirmatory arm at 4 runs each, plus 8 clean runs (40 runs):
faulty, d = 32, g = 3, p in {1e-5, 1e-12}: 4 origins per p, each at {O0, O2} x {W, B}, 1 run per task
(32 runs, 4 per cell); clean: 2 origins at {O0, O2} x {W, B}, 1 run per task (8 runs). Model: the pinned
Claude model (harness/claude_arm.MODEL), plan key "claude". Fresh origins, built exactly as
harness/build_tasks.py builds a phase (same writer, random order, OS-random seeds, truth manifest).
"""
from harness import build_tasks as B
from testbed import constants as K
from testbed import generator as gen
from testbed import tasks as T


def items_claude(phase):
    assert phase == "claude"
    items = []
    for faulty, ps, n in ((True, K.P_LLM, 4), (False, (None,), 2)):
        for p in ps:
            for _ in range(n):
                s = gen.new_secret(); oid = T.new_origin_id()
                o = gen.make_origin(s, d=B.D, faulty=True, p=p, g=B.G) if faulty else gen.make_origin(s, d=B.D, faulty=False)
                for lv in ("O0", "O2"):
                    for mode in ("W", "B"):
                        items.append(dict(secret=s, origin=o, level=lv, mode=mode, origin_id=oid, repeat=1))
    return items, {"claude": None}


if __name__ == "__main__":
    B.items_for = items_claude
    B.main("claude")
