"""Build the release bundle (PROJECT_INSTRUCTIONS G5: code, networks, prompts, transcripts, scorer).
Builds locally only; it publishes nothing.

    .venv/bin/python -m analysis.release            -> dist/needles-in-the-weights-<commit>/ and .tar.gz

Layout of the bundle: a `git archive` of HEAD (code, prompts, scorer, blind tasks, reports, manifests),
plus the generated outputs kept out of Git: truth/ (networks and needle parameters) and runs/
(transcripts, tool logs, scores, scripted-ladder records). Scratch directories are left out.

Redactions, applied to text files only, so no number changes:
- the home directory name in absolute paths (/Users/<name> -> /Users/USER);
- Claude Code session and message UUIDs, mapped consistently to uuid-redacted-NNNN.
Binary files (.npz networks) are copied byte for byte. Every released file is listed with its
sha256 in RELEASE_MANIFEST.sha256; files that were redacted are also listed with the sha256 of the
original, so they can be matched against analysis/manifests/*.sha256.
"""
import hashlib, io, json, os, re, shutil, subprocess, tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DATA = ["truth", "runs/g0", "runs/g1", "runs/g2", "runs/g2_run1", "runs/g3", "runs/pilot", "runs/claude",
        "runs/claude_canary"]
SKIP_DIRS = {"scratch", "sandbox_scratch"}
TEXT = (".jsonl", ".json", ".sb", ".txt", ".out", ".md")
HOME = os.path.expanduser("~")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
FORBIDDEN = [HOME, os.path.basename(HOME) + "/", "-" + os.path.basename(HOME) + "-"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def is_text(rel):
    return rel.endswith(TEXT) or ".jsonl.prev-" in rel


def redact(text, umap):
    text = text.replace(HOME, "/Users/USER")
    return UUID.sub(lambda m: umap.setdefault(m.group(0), f"uuid-redacted-{len(umap) + 1:04d}"), text)


def main():
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert not dirty, "commit first: the bundle's code must equal a commit"
    name = f"needles-in-the-weights-{commit}"
    out = os.path.join(ROOT, "dist", name)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; move it aside first (this script never deletes)")
    os.makedirs(out)
    arch = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    tarfile.open(fileobj=io.BytesIO(arch)).extractall(out, filter="data")

    umap, rows, redacted = {}, [], []
    for top in DATA:
        for dp, dns, fns in os.walk(os.path.join(ROOT, top)):
            dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
            for fn in sorted(fns):
                src = os.path.join(dp, fn)
                rel = os.path.relpath(src, ROOT)
                dst = os.path.join(out, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                raw = open(src, "rb").read()
                if is_text(rel):
                    new = redact(raw.decode("utf-8"), umap).encode("utf-8")
                    if new != raw:
                        redacted.append((rel, sha(raw)))
                    open(dst, "wb").write(new)
                else:
                    shutil.copyfile(src, dst)

    bad = []
    for dp, _, fns in os.walk(out):
        for fn in fns:
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, out)
            b = open(p, "rb").read()
            rows.append((rel, sha(b)))
            if is_text(rel) or rel.endswith((".py", ".sh")):
                t = b.decode("utf-8", "replace")
                bad += [(rel, f) for f in FORBIDDEN if f in t]
    assert not bad, f"personal path left in: {bad[:5]}"
    with open(os.path.join(out, "RELEASE_MANIFEST.sha256"), "w") as fh:
        fh.writelines(f"{h}  {r}\n" for r, h in sorted(rows))
    with open(os.path.join(out, "RELEASE_REDACTIONS.tsv"), "w") as fh:
        fh.write("file\tsha256_before_redaction\n")
        fh.writelines(f"{r}\t{h}\n" for r, h in sorted(redacted))
    with open(os.path.join(out, "RELEASE_INFO.json"), "w") as fh:
        json.dump(dict(commit=commit, files=len(rows), redacted_files=len(redacted), uuids_redacted=len(umap),
                       data_dirs=DATA, skipped_dirs=sorted(SKIP_DIRS)), fh, indent=1)
    tgz = out + ".tar.gz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(out, arcname=name)
    print(json.dumps(dict(bundle=os.path.relpath(out, ROOT), tarball=os.path.relpath(tgz, ROOT), files=len(rows),
                          redacted_files=len(redacted), uuids=len(umap),
                          tar_mb=round(os.path.getsize(tgz) / 1e6, 1))))


if __name__ == "__main__":
    main()
