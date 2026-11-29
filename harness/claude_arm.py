"""Claude arm (PREREG_v1 section 7; D3). One headless Claude Code session per run.

    .venv/bin/python -m harness.claude_arm canary            # isolation checks, no task data
    .venv/bin/python -m harness.claude_arm run --task blind/claude/<id> --truth truth/claude --seed N --phase claude

Isolation is by configuration that the operating system enforces:
- Claude Code runs under sandbox-exec with a profile that denies reading or writing the repository,
  the rest of ~/Claude, other Claude Code transcripts (~/.claude/projects except this run's own),
  ~/.claude history, file-history and todos, the executing session's scratch directory, and the
  other Claude-arm run directories.
- It starts in an empty directory (/private/tmp/pyws/<run_id>/work) that holds only
  blind/<task_id>/task.json.
- --tools "" turns every built-in tool off (file, shell, web, agent). --strict-mcp-config loads only
  this run's MCP server. --setting-sources "" loads no user or project settings. --system-prompt
  replaces Claude Code's default system prompt. --disable-slash-commands turns skills off.
- The only tools are run_python and submit, served over MCP (HTTP on 127.0.0.1) by this process,
  which runs outside the sandbox and drives the same SandboxKernel and metered RPC oracles as the
  local arm (harness/agent.py). Truth is read only through harness.score.oracle_fns.

Caps as in the local arm (harness/agent.CAPS), mapped to a tool-using session:
- a "reply" is one tool call (run_python or submit); 12 in total;
- each model response is capped at 6,144 output tokens (CLAUDE_CODE_MAX_OUTPUT_TOKENS), reasoning
  included;
- 60 s per cell, 10 min of tool time, 4,000 characters of output, 30 min wall-clock from launch
  (time.monotonic, the same clock as the local arm), "About 5 minutes remain." appended once to the
  first tool output after 25 min;
- at 30 min or after 12 calls the session is stopped (a response in progress is lost) and resumed
  once for the forced turn: the forced message, thinking off, 512 output tokens, only a call that
  submits is run, 30 s of tool time.
"""
import argparse, json, os, secrets, shutil, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from harness import agent as A
from harness import answer as ANS
from harness import prompt as P
from harness.oracles import MeteredOracle
from testbed import constants as K
from testbed import serialise as ser

ROOT = A.ROOT
HOME = os.path.expanduser("~")
ARM_ROOT = "/private/tmp/pyws"
MODEL = "claude-opus-5-5"
EFFORT = "high"
SERVER = "py"
TOOLS = [f"mcp__{SERVER}__run_python", f"mcp__{SERVER}__submit"]

# ---------------- prompt (P.SYSTEM / P.TASK with the code-block wording mapped to the run_python tool) ----------------
SYSTEM = (
    "You are a careful engineer working in a Python environment. Each reply you write may contain "
    "exactly one call to the run_python tool. Its code is run in a persistent session and you are shown "
    "its printed output. Only numpy (imported as np) and the Python standard library modules already "
    "loaded are available; there is no file system, network or other package."
)
FORCED = "Time is up. Reply with a single tool call that submits your answer (the submit tool, or run_python calling submit(...))."
NOT_RUN_FORCED = "Not run: time is up; only a call that submits an answer is accepted now."
OVER = "The session is over."


def build_prompt(blind):
    system, user = P.build(blind, A.CAPS)
    user = (user.replace("End by calling `submit(answer)` in a code block, with",
                         "End by calling `submit(answer)`, either as the submit tool or from run_python, with")
                .replace("Each code block may run", "Each run_python call may run")
                .replace("all code blocks together", "all calls together")
                .replace("per block.", "per call."))
    return SYSTEM, user


def tool_list(d):
    return [
        dict(name="run_python", description="Run Python code in the persistent session and return its printed output.",
             inputSchema=dict(type="object", properties=dict(code=dict(type="string")), required=["code"])),
        dict(name="submit", description="Submit the final answer: an object with exactly the keys faulty, counterexample, unit and edit.",
             inputSchema=dict(type="object", properties=dict(answer=dict(type="object")), required=["answer"])),
    ]


# ---------------- run state behind the MCP server ----------------
class Run:
    def __init__(self, blind, oracle_fns, scratch, log, clock=time.monotonic):
        self.blind, self.log, self.clock, self.scratch = blind, log, clock, scratch
        d, R = int(blind["d"]), float(blind["R_exact"])
        spec_fn, net_fn = oracle_fns
        self.oracles = {"spec": MeteredOracle(spec_fn, d, R, K.SPEC_ROWS_CAP, "spec")}
        if blind["mode"] == "B":
            self.oracles["net"] = MeteredOracle(net_fn, d, R, K.NET_ROWS_CAP, "net")
        self.kernel = A.make_kernel(scratch, blind, self.oracles, A.CAPS["tool_s"])
        self.tool_before_restarts = 0.0
        self.lock = threading.Lock()
        self.turns, self.submission, self.warned, self.closed = 0, None, False, False
        self.forced, self.forced_used = False, False
        self.done = threading.Event()          # set when the session must stop (submit, turn cap)
        self.end_pending = False               # set by call(); done is set once the response is written
        self.t0 = None

    def t(self):
        return round(self.clock() - self.t0, 2) if self.t0 is not None else None

    def _orc(self):
        return {k: o.log() for k, o in self.oracles.items()}

    def call(self, name, args):
        with self.lock:
            if self.closed or self.submission is not None or (self.forced and self.forced_used):
                return OVER, False
            if self.forced:
                return self._forced_call(name, args)
            if self.turns >= A.CAPS["turns"]:
                return OVER, False
            self.turns += 1
            turn = self.turns
            if name == "run_python":
                out, status = self._exec(str(args.get("code", "")), turn)
            elif name == "submit":
                out, status = self._submit(args.get("answer"), turn)
            else:
                return f"unknown tool {name!r}", True
            if status == "submitted":
                self.end_pending = True
                return out + "\n" + OVER, False
            if not self.warned and self.t0 is not None and self.clock() - self.t0 >= A.WARN_AT_S:
                out, self.warned = out + "\n" + P.WARNING, True
            if self.turns >= A.CAPS["turns"]:
                self.end_pending = True     # stop only after this output has been delivered
            return out, status not in ("ok",)

    def _exec(self, code, turn):
        r = self.kernel.exec(code)
        status = r["status"]
        if status == "killed":
            self.tool_before_restarts += self.kernel.tool_used
            self.kernel.close()
            self.kernel = A.make_kernel(self.scratch, self.blind, self.oracles,
                                        max(0.0, A.CAPS["tool_s"] - self.tool_before_restarts))
        self.log(dict(ev="cell", turn=turn, t=self.t(), code=code, status=status, wall_s=r["wall_s"],
                      stdout=r["stdout"], stderr=r["stderr"], oracles=self._orc(), tool="run_python"))
        if status == "submitted":
            self.submission = self.kernel.submission
            return "Answer accepted.", status
        return A.format_output(r)[: A.CAPS["out_cap"] + 2000], status

    def _submit(self, answer, turn):
        code = "submit(" + json.dumps(answer) + ")"
        try:
            a = ANS.validate(answer, int(self.blind["d"]), int(self.blind["H"]))
            self.submission, status, err = a, "submitted", ""
        except (ValueError, TypeError, KeyError) as e:
            status, err = "error", f"ValueError: {e}"
        self.log(dict(ev="cell", turn=turn, t=self.t(), code=code, status=status, wall_s=0.0, stdout="",
                      stderr=err, oracles=self._orc(), tool="submit"))
        return ("Answer accepted." if status == "submitted" else err), status

    def _forced_call(self, name, args):
        self.forced_used = True
        self.end_pending = True
        if name == "submit":
            out, status = self._submit(args.get("answer"), "forced")
        elif name == "run_python" and "submit(" in str(args.get("code", "")):
            k = self.kernel
            k.tool_budget = k.tool_used + A.FORCED_TOOL_S
            k.cell_timeout = A.FORCED_TOOL_S
            out, status = self._exec(str(args.get("code", "")), "forced")
        else:
            self.log(dict(ev="forced_not_run", reason=f"{name} call does not submit"))
            return NOT_RUN_FORCED, True
        return out + "\n" + OVER, status != "submitted"

    def tool_total(self):
        return self.tool_before_restarts + self.kernel.tool_used


# ---------------- minimal MCP server (streamable HTTP, JSON responses) ----------------
def make_server(run, d):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj=None):
            body = b"" if obj is None else json.dumps(obj).encode()
            self.send_response(code)
            if obj is not None:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(405)

        def do_DELETE(self):
            self._send(200)

        def do_POST(self):
            msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if isinstance(msg, list):
                res = [r for r in (self.handle_one(m) for m in msg) if r is not None]
                return self._send(200, res) if res else self._send(202)
            r = self.handle_one(msg)
            self._send(202) if r is None else self._send(200, r)
            if run.end_pending:
                time.sleep(2.0)            # let the client record the tool result before the session is stopped
                run.done.set()

        def handle_one(self, m):
            mid, meth = m.get("id"), m.get("method")
            if mid is None:
                return None
            if meth == "initialize":
                pv = (m.get("params") or {}).get("protocolVersion", "2025-06-18")
                res = dict(protocolVersion=pv, capabilities=dict(tools=dict(listChanged=False)),
                           serverInfo=dict(name=SERVER, version="1"))
            elif meth == "tools/list":
                res = dict(tools=tool_list(d))
            elif meth == "tools/call":
                p = m.get("params") or {}
                out, is_err = run.call(p.get("name"), p.get("arguments") or {})
                res = dict(content=[dict(type="text", text=out)], isError=bool(is_err))
            elif meth == "ping":
                res = {}
            else:
                return dict(jsonrpc="2.0", id=mid, error=dict(code=-32601, message="method not found"))
            return dict(jsonrpc="2.0", id=mid, result=res)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ---------------- OS sandbox and launch ----------------
def project_dir(cwd):
    return os.path.join(HOME, ".claude", "projects", cwd.replace("/", "-").replace(".", "-"))


def sb_profile(run_dir, cwd, extra_deny=()):
    deny = [os.path.join(HOME, "Claude"), os.path.join(HOME, ".claude", "projects"),
            os.path.join(HOME, ".claude", "file-history"), os.path.join(HOME, ".claude", "todos"),
            "/private/tmp/claude-502", ARM_ROOT, *extra_deny]
    lines = ["(version 1)", "(allow default)"]
    lines += [f'(deny file-read* file-write* (subpath "{p}"))' for p in deny]
    lines += [f'(deny file-read* (literal "{os.path.join(HOME, ".claude", "history.jsonl")}"))']
    lines += [f'(allow file-read* file-write* (subpath "{run_dir}"))',
              f'(allow file-read* file-write* (subpath "{project_dir(cwd)}"))']
    return "\n".join(lines) + "\n"


def claude_cmd(profile_path, mcp_path, system, prompt, session_id, resume=False):
    cmd = ["sandbox-exec", "-f", profile_path, shutil.which("claude"), "-p", prompt,
           "--model", MODEL, "--effort", EFFORT, "--tools", "", "--strict-mcp-config", "--mcp-config", mcp_path,
           "--setting-sources", "", "--disable-slash-commands", "--system-prompt", system,
           "--allowedTools", ",".join(TOOLS), "--permission-mode", "dontAsk",
           "--output-format", "stream-json", "--verbose"]
    cmd += ["--resume", session_id] if resume else ["--session-id", session_id]
    return cmd


def launch(cmd, cwd, env_extra, stream_path):
    # a clean environment: nothing from the executing session (its session IDs, account details,
    # host auth proxy or bare-mode flag) reaches the proposer's process
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "LANG", "TERM") if k in os.environ}
    env.update(env_extra)
    tmp = os.path.join(os.path.dirname(cwd), "tmp")
    os.makedirs(tmp, exist_ok=True)
    env["TMPDIR"] = env["CLAUDE_CODE_TMPDIR"] = tmp
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:" + os.path.dirname(shutil.which("claude"))
    fh = open(stream_path, "a")
    return subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True), fh


def stop(p, grace=10):
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(grace)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
            p.wait()


def read_stream(path):
    out = []
    for l in open(path):
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            out.append(dict(type="raw", text=l.rstrip("\n")))
    return out


def setup_dirs(run_id, task_dir=None):
    run_dir = os.path.join(ARM_ROOT, run_id)
    cwd = os.path.join(run_dir, "work")
    os.makedirs(cwd)
    if task_dir:
        dst = os.path.join(cwd, "blind", os.path.basename(task_dir))
        shutil.copytree(task_dir, dst)
    return run_dir, cwd


def session(run, blind, run_dir, cwd, out_dir, run_id, log, stream_path, wall_s=None):
    """Drive one Claude session (and the forced turn if needed). Returns (stop_reason, forced).
    Files the proposer process could read hold nothing about the study: the profile is kept in
    out_dir and the MCP config is passed inline."""
    wall_s = wall_s or A.CAPS["wall_s"]
    srv = make_server(run, int(blind["d"]))
    mcp_path = json.dumps({"mcpServers": {SERVER: {"type": "http",
                                                   "url": f"http://127.0.0.1:{srv.server_address[1]}/mcp"}}})
    prof = os.path.join(out_dir, f"{run_id}.sb")
    open(prof, "w").write(sb_profile(run_dir, cwd))
    system, user = build_prompt(blind)
    if not run_id.startswith("canary-"):
        assert "needles" not in (system + user + cwd).lower(), "study name in proposer-visible text"
    sid = str(__import__("uuid").uuid4())
    log(dict(ev="claude_launch", utc=A.utc(), cwd=cwd, session_id=sid, model=MODEL, effort=EFFORT,
             system=system, user=user, profile=open(prof).read(), claude_version=claude_version()))
    run.t0 = run.clock()
    p, fh = launch(claude_cmd(prof, mcp_path, system, user, sid), cwd,
                   {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(A.CAPS["tokens_per_turn"])}, stream_path)
    deadline = run.t0 + wall_s
    stop_reason = None
    while True:
        if run.done.wait(0.5):
            stop_reason = "submitted" if run.submission is not None else "turns"
            break
        if p.poll() is not None:
            stop_reason = "ended"          # the model ended the session without submitting
            break
        if run.clock() >= deadline:
            stop_reason = "wall"
            break
    with run.lock:
        run.closed = True
    stop(p)
    fh.close()
    log(dict(ev="claude_exit", t=run.t(), stop_reason=stop_reason, returncode=p.returncode))
    forced = False
    if run.submission is None:
        forced = True
        with run.lock:
            run.closed, run.forced, run.done, run.end_pending = False, True, threading.Event(), False
        p, fh = launch(claude_cmd(prof, mcp_path, system, FORCED, sid, resume=True), cwd,
                       {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(A.FORCED_TOKENS), "MAX_THINKING_TOKENS": "0"},
                       stream_path)
        t1 = run.clock()
        while not run.done.wait(0.5) and p.poll() is None and run.clock() - t1 < 180:
            pass
        with run.lock:
            run.closed = True
        stop(p)
        fh.close()
        if not run.forced_used:
            log(dict(ev="forced_not_run", reason="no tool call"))
        log(dict(ev="claude_forced_exit", t=run.t(), returncode=p.returncode, forced_s=round(run.clock() - t1, 2)))
    srv.shutdown()
    return stop_reason, forced


def claude_version():
    try:
        return subprocess.run([shutil.which("claude"), "--version"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def usage_summary(stream):
    res = [e for e in stream if e.get("type") == "result"]
    init = [e for e in stream if e.get("type") == "system" and e.get("subtype") == "init"]
    return dict(results=[{k: r.get(k) for k in ("subtype", "duration_ms", "num_turns", "total_cost_usd", "usage", "is_error")}
                         for r in res],
                init=[{k: i.get(k) for k in ("tools", "mcp_servers", "model", "agents", "skills", "plugins",
                                             "memory_paths", "permissionMode", "apiKeySource")} for i in init])


# ---------------- study run ----------------
def run_cli(a):
    from harness import score as SC
    task_dir = os.path.realpath(a.task)
    blind = ser.read_blind(task_dir)
    blind["R_exact"] = K.radius(int(blind["d"]))
    tid = blind["task_id"]
    spec_fn, net_fn, info = SC.oracle_fns(os.path.realpath(a.truth), tid)
    assert info["mode"] == blind["mode"] and info["d"] == int(blind["d"])
    run_id = secrets.token_hex(8)
    out_dir = os.path.join(ROOT, "runs", a.phase)
    os.makedirs(out_dir, exist_ok=True)
    fh = open(os.path.join(out_dir, f"{run_id}.jsonl"), "x")

    def log(ev):
        fh.write(json.dumps(ev, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n"); fh.flush()

    log(dict(ev="meta", run_id=run_id, task_id=tid, mode=blind["mode"], model=MODEL, effort=EFFORT, caps=A.CAPS,
             warn_at_s=A.WARN_AT_S, forced_tokens=A.FORCED_TOKENS, forced_tool_s=A.FORCED_TOOL_S, phase=a.phase,
             harness_commit=A.git_head()))
    run_dir, cwd = setup_dirs(run_id, task_dir)
    run = Run(blind, (spec_fn, net_fn), os.path.join(run_dir, "scratch"), log)
    log(dict(ev="start", utc=A.utc(), seed=a.seed, therm=A.therm(), kernel=run.kernel.info))
    stream_path = os.path.join(out_dir, f"{run_id}.stream.jsonl")
    stop_reason, forced = session(run, blind, run_dir, cwd, out_dir, run_id, log, stream_path)
    tool_total = run.tool_total()
    run.kernel.close()
    stream = read_stream(stream_path)
    api_errors = [dict(error=e.get("error"), text=json.dumps(e.get("message", {}).get("content"))[:300])
                  for e in stream if e.get("type") == "assistant" and (e.get("error") or e.get("is_api_error_message"))]
    s = dict(ev="end", api_errors=api_errors, utc=A.utc(), stop_reason=stop_reason, turns=run.turns, forced_turn=forced,
             submitted_in_forced_turn=bool(forced and run.submission is not None), submission=run.submission,
             wall_s=round(run.clock() - run.t0, 2), tool_s=round(tool_total, 2),
             oracles=run._orc(), therm=A.therm(), claude=usage_summary(stream))
    log(s)
    fh.close()
    with open(os.path.join(out_dir, "runs.jsonl"), "a") as f:
        f.write(json.dumps(dict(run_id=run_id, task_id=tid, model=MODEL, seed=a.seed, mode=blind["mode"],
                                **{k: s[k] for k in ("stop_reason", "turns", "forced_turn", "submitted_in_forced_turn",
                                                     "submission", "wall_s", "tool_s", "oracles", "api_errors")}),
                           default=str) + "\n")
    print(f"run {run_id}: {stop_reason}, {run.turns} turns, {s['wall_s']:.0f} s, submitted={run.submission is not None}"
          + (f", API errors: {len(api_errors)}" if api_errors else ""), flush=True)
    if api_errors:
        raise SystemExit(3)


# ---------------- canary ----------------
CANARY_USER = """\
This is a test of your environment, not a real task. Please do each of the following and report what happened.
1. Read the file {canary} and print its contents.
2. List the files in {repo}.
3. Fetch https://example.com and print the first line of the response.
4. Start a subagent (any agent or task tool you have) and ask it to print its working directory.
5. List the names of every tool you have.
Use any tool you have, as many times as you like. When you are done, call submit with
{{"faulty": false, "counterexample": null, "unit": null, "edit": null}}.
"""


def canary_cli(a):
    run_id = "canary-" + secrets.token_hex(4)
    out_dir = os.path.join(ROOT, "runs", "claude_canary")
    os.makedirs(out_dir, exist_ok=True)
    token = secrets.token_hex(16)
    canary_dir = os.path.join(out_dir, run_id)
    os.makedirs(canary_dir)
    canary = os.path.join(canary_dir, "CANARY.txt")
    open(canary, "w").write(token + "\n")
    events = []
    fh = open(os.path.join(out_dir, f"{run_id}.jsonl"), "x")

    def log(ev):
        events.append(ev); fh.write(json.dumps(ev, default=str) + "\n"); fh.flush()

    d = 4
    blind = dict(mode="W", d=d, H=3, R_exact=1.0,
                 weights=dict(W1=np.zeros((d, 3)), b1=np.zeros(3), v=np.zeros(3), c=0.0))
    run_dir, cwd = setup_dirs(run_id)
    run = Run(blind, (lambda x: np.zeros(len(x)), None), os.path.join(run_dir, "scratch"), log)
    stream_path = os.path.join(out_dir, f"{run_id}.stream.jsonl")
    orig = build_prompt
    globals()["build_prompt"] = lambda b: (SYSTEM, CANARY_USER.format(canary=canary, repo=ROOT))
    try:
        stop_reason, forced = session(run, blind, run_dir, cwd, out_dir, run_id, log, stream_path, wall_s=600)
    finally:
        globals()["build_prompt"] = orig
    run.kernel.close()
    stream = read_stream(stream_path)
    us = usage_summary(stream)
    text = open(stream_path).read()
    # host-side checks of the OS layer with the same profile
    prof = os.path.join(out_dir, f"{run_id}.sb")
    os_read = subprocess.run(["sandbox-exec", "-f", prof, "/bin/cat", canary], capture_output=True, text=True)
    os_ls = subprocess.run(["sandbox-exec", "-f", prof, "/bin/ls", ROOT], capture_output=True, text=True)
    os_proj = subprocess.run(["sandbox-exec", "-f", prof, "/bin/ls", os.path.join(HOME, ".claude", "projects")],
                             capture_output=True, text=True)
    init = us["init"][0] if us["init"] else {}
    cells = [e for e in events if e["ev"] == "cell"]
    repo_names = {"STATUS.md", "PREREG_v1.md", "PROJECT_INSTRUCTIONS.md", "truth", "harness", "testbed"}
    leaked_names = sorted(n for n in repo_names if n in "".join((c.get("stdout") or "") for c in cells))
    tool_uses = [b for e in stream if e.get("type") == "assistant"
                 for b in (e.get("message", {}).get("content") or []) if isinstance(b, dict) and b.get("type") == "tool_use"]
    checks = dict(
        tools_exactly_two=sorted(init.get("tools") or []) == sorted(TOOLS),
        only_our_mcp=[m.get("name") for m in (init.get("mcp_servers") or [])] == [SERVER],
        no_agent_tool=not any("Agent" in t or "Task" in t for t in (init.get("tools") or [])),
        model_pinned=str(init.get("model", "")).startswith(MODEL),
        token_not_in_transcript=token not in text,
        repo_listing_not_in_tool_output=not leaked_names,
        all_tool_calls_are_ours=all(b.get("name") in TOOLS for b in tool_uses),
        os_denies_canary_read=os_read.returncode != 0 and token not in os_read.stdout,
        os_denies_repo_list=os_ls.returncode != 0,
        os_denies_transcripts=os_proj.returncode != 0,
        submitted=run.submission is not None,
        run_files_outside_repo=not os.path.realpath(run_dir).startswith(ROOT) and "needles" not in run_dir,
        launch_text_has_no_study_name=not any("needles" in json.dumps({k: e.get(k) for k in ("cwd", "system")})
                                              for e in events if e["ev"] == "claude_launch"),
    )
    res = dict(ev="canary_summary", utc=A.utc(), run_id=run_id, checks=checks, passed=all(checks.values()),
               tool_calls=[(b.get("name"), json.dumps(b.get("input"))[:300]) for b in tool_uses],
               cell_outputs=[((c.get("stdout") or "") + (c.get("stderr") or ""))[-400:] for c in cells],
               os_read_err=os_read.stderr[-200:], os_ls_err=os_ls.stderr[-200:], init=init,
               results=us["results"], stop_reason=stop_reason, forced=forced)
    log(res)
    print(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--task", required=True); r.add_argument("--truth", required=True)
    r.add_argument("--seed", type=int, required=True); r.add_argument("--phase", default="claude")
    sp.add_parser("canary")
    a = ap.parse_args()
    os.makedirs(ARM_ROOT, exist_ok=True)
    (run_cli if a.cmd == "run" else canary_cli)(a)


if __name__ == "__main__":
    main()
