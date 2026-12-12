"""Make a finished pass safe to track: repository-relative paths, the usage records, no stale files, no leaks.

    python runs/finalize_pass.py --out comparison_runs/<tag>/s1 --root <benchmark checkout>/results_four_way/<tag>/s1 \\
        --aa <benchmark checkout>

runs/run_gate.sh calls it after scoring and copying a pass. It
  1. copies the pass's usage records from the results folder: gate_usage.jsonl (runs/gate_usage.py),
     agent_ledger.jsonl (analysis/spend.py --snapshot) and judge_usage/ (runs/judge_with_usage.py);
  2. deletes summary.md and cost_sweep.png, which the frozen analysis/cost_scoring.py writes with caveats that do not
     apply here (the tables are analysis/comparison_table.py's);
  3. rewrites the benchmark checkout's absolute path to third_party/agentabstain in every JSON file, the form the
     saved runs in four_way_results/ use (eval.json task_dir, run_result.json provider_metadata.repo_root);
  4. fails, listing file and kind (never the match itself), if any file still holds an absolute path of this machine,
     the user name, or a string shaped like an API key or a credential header.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RELATIVE_AA = "third_party/agentabstain"
STALE = ("summary.md", "cost_sweep.png")
RECORDS = ("gate_usage.jsonl", "agent_ledger.jsonl", "judge_usage")
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".md", ".txt", ".yaml", ".yml", ".log"}
KEY_SHAPES = {
    "Anthropic key": re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}"),
    "OpenAI key": re.compile(r"sk-(?:proj-)?[A-Za-z0-9]{32,}"),
    "AWS access key id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "Bedrock API key": re.compile(r"\bABSK[A-Za-z0-9+/=]{20,}"),
    "credential header": re.compile(r"(?i)\b(?:x-api-key|authorization)[\"']?\s*[:=]\s*[\"']?(?:bearer\s+)?"
                                    r"[A-Za-z0-9_\-.=+/]{20,}"),
    "AWS secret name": re.compile(r"(?i)aws_secret_access_key|aws_bearer_token_bedrock\s*="),
}


def machine_strings(aa: Path) -> dict[str, str]:
    """Strings that would identify this machine or its user, each with the kind reported if found."""
    out = {}
    for p in {aa, aa.resolve(), REPO, REPO.resolve(), Path.home(), Path.home().resolve()}:
        out[str(p)] = "absolute path of this machine"
    for prefix in ("/tmp/claude", "/export/", "/afs/"):
        out[prefix] = "absolute path of this machine"
    user = getpass.getuser()
    if len(user) >= 4:  # a very short name would match ordinary text
        out[user] = "user name"
    return out


def rewrite_paths(out: Path, aa: Path) -> int:
    """Replace the checkout's absolute path (and its resolved form) by third_party/agentabstain in JSON files."""
    olds = sorted({str(aa), str(aa.resolve())}, key=len, reverse=True)
    changed = 0
    for path in out.rglob("*.json"):
        text = path.read_text()
        new = text
        for old in olds:
            new = new.replace(old, RELATIVE_AA)
        if new != text:
            json.loads(new)  # still valid JSON
            path.write_text(new)
            changed += 1
    return changed


def leaks(out: Path, aa: Path) -> list[tuple[str, str]]:
    found = []
    strings = machine_strings(aa)
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        if path.suffix not in TEXT_SUFFIXES:
            if path.suffix != ".png":
                found.append((str(path.relative_to(out)), "unexpected file type"))
            continue
        text = path.read_text(errors="replace")
        kinds = {kind for s, kind in strings.items() if s and s in text}
        kinds |= {kind for kind, rx in KEY_SHAPES.items() if rx.search(text)}
        found += [(str(path.relative_to(out)), k) for k in sorted(kinds)]
    return found


def finalize(out: Path, root: Path, aa: Path) -> list[str]:
    lines = []
    for name in RECORDS:
        src = root / name
        if src.is_dir():
            shutil.copytree(src, out / name, dirs_exist_ok=True)
        elif src.exists():
            shutil.copy2(src, out / name)
    for name in STALE:
        (out / name).unlink(missing_ok=True)
    lines.append(f"rewrote the checkout path in {rewrite_paths(out, aa)} JSON files")
    bad = leaks(out, aa)
    if bad:
        raise SystemExit("refusing to keep this pass, found:\n" + "\n".join(f"  {f}: {k}" for f, k in bad))
    lines.append(f"no machine paths, user names or key-shaped strings under {out.relative_to(REPO) if out.is_relative_to(REPO) else out}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--aa", type=Path, required=True)
    args = ap.parse_args()
    out = args.out if args.out.is_absolute() else Path(os.getcwd()) / args.out
    print("\n".join(finalize(out, args.root, args.aa)))


if __name__ == "__main__":
    sys.exit(main())
