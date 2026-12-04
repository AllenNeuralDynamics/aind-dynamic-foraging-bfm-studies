#!/usr/bin/env python3
"""Helpers for the claims-check GitHub Action (.github/workflows/claims-check.yml; studies#167).

The Action runs a claims check (the dispatcher `posthoc-reporting` skill and its claims-check
rubric) on a report pull request when someone adds the `claims-check` label. This script does
everything around the reviewer itself:

    targets  --base REF                 version-2 reports this PR touches whose record is missing or stale
    rounds   --base REF --report PATH   exit 1 if this PR already has 3 records for the report
    prepare  --base REF --report PATH --out DIR [--rubric FILE --rubric-version V]
                                        the pinned tree (no .git), the diff against the last live
                                        version, the claim values at both commits, and the brief
    inputs   --report PATH --response FILE --out FILE
                                        the record's inputs: the claims' JSON files and every file
                                        a verdict cites (files opened but not cited stay out)
    comment  --report PATH --response FILE --record FILE [--run-url URL]
                                        the PR comment: a scorecard per rubric check (C0 first) and
                                        each finding with Copilot's own severity badge

Paths are repository-relative. The reviewer reads only the pinned tree and the starting points.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "studies" / "util"))
import claims_check  # noqa: E402

ITEMS = [f"C{i}" for i in range(10)]
ITEM_NAMES = {
    "C0": "Claim value traced to its producer line", "C1": "Claim supported by its value",
    "C2": "Claim agrees with figures and tables", "C3": "Prose numbers have a source",
    "C4": "No stale text", "C5": "Needed caveats present", "C6": "Estimands consistent",
    "C7": "n and uncertainty on every number", "C8": "Changed claims have a CHANGELOG entry",
    "C9": "Verdicts can change with the data and match their tables"}
SEVERITIES = claims_check.SEVERITIES
MAX_ROUNDS = 3
BADGE = "https://github.githubassets.com/static/images/icons/copilot-code-review/{level}-v2-{theme}"


def git(*args: str, root: Path = REPO) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout


def show(ref: str, path: str, root: Path = REPO) -> str | None:
    r = subprocess.run(["git", "-C", str(root), "show", f"{ref}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def frontmatter(text: str | None) -> dict:
    try:
        return claims_check.split_frontmatter(text)[0] if text else {}
    except ValueError:
        return {}


def resolve(doc, pointer: str):
    for k in pointer.strip("/").split("/") if pointer.strip("/") else []:
        k = k.replace("~1", "/").replace("~0", "~")
        doc = doc[int(k)] if isinstance(doc, list) else doc[k]
    return doc


def response_json(text: str) -> dict:
    """The first JSON object in a reviewer's response (the rubric writes it before its summary)."""
    start = text.find("{")
    if start < 0:
        return {}
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


def entries(resp: dict) -> list[dict]:
    """Every entry with a `severity` key, in any list of the response (claims-check/3)."""
    return [e for v in resp.values() if isinstance(v, list) for e in v if isinstance(e, dict) and "severity" in e]


# -- targets and rounds ---------------------------------------------------------------------------
def targets(base: str, root: Path = REPO) -> list[str]:
    """Version-2 reports in studies this PR touches whose newest claims-check record is missing
    or stale (a draft counts too: run 1 happens before a report goes live)."""
    changed = git("diff", "--name-only", f"{base}...HEAD", root=root).splitlines()
    studies = {"/".join(c.split("/")[:2]) for c in changed if c.startswith("studies/") and c.count("/") >= 2}
    out = []
    for s in sorted(studies):
        for p in sorted((root / s / "analysis" / "reports").glob("r*-*.md")):
            fm = frontmatter(p.read_text())
            if fm.get("schema_version") != 2 or fm.get("status") in ("superseded", "retracted"):
                continue
            study, rid = root / s, p.name.split("-")[0]
            recs = claims_check.records(study, rid)
            if not recs or claims_check.stale_reasons(root, study, claims_check.read_header(recs[-1])):
                out.append(str(p.relative_to(root)))
    return out


def rounds(base: str, report: str, root: Path = REPO) -> int:
    """Claims-check records of this report added by this PR."""
    rid = Path(report).name.split("-")[0]
    added = git("diff", "--name-only", "--diff-filter=A", f"{base}...HEAD", root=root).splitlines()
    rec_dir = str(Path(report).parents[2] / claims_check.RECORD_DIR)
    return sum(1 for a in added if a.startswith(rec_dir + "/") and
               (m := claims_check.RECORD_NAME.match(Path(a).name)) and m.group(1) == rid)


# -- prepare --------------------------------------------------------------------------------------
BRIEF = """You are the claims check for one report. Your instructions are the rubric at:
  {rubric}
(rubric_version: {rubric_version}). Follow it exactly.

Read-only tree of the repository at the report's commit (studies {sha}; it has no git history):
  {pinned}
Read only files in this tree and the starting points below.

Starting points:
- the report: {pinned}/{report}
- the diff against its last live version ({live}): {out}/diff_vs_last_live.patch
- each claim pointer resolved at both commits: {out}/claim_values.json

Write your JSON and markdown summary to exactly this file, and write nothing else anywhere:
  {out}/response.md
Then reply with only that path and one line of counts (claims by verdict; findings by severity).
"""


def prepare(base: str, report: str, out: Path, rubric: str, rubric_version: str, root: Path = REPO) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sha = git("rev-parse", "HEAD", root=root).strip()
    pinned = out / "pinned"
    pinned.mkdir(exist_ok=True)
    tar = subprocess.run(["git", "-C", str(root), "archive", "--format=tar", sha], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(pinned)], input=tar, check=True)
    base_sha = git("rev-parse", base, root=root).strip()
    live_text = show(base_sha, report, root)
    live = base_sha if frontmatter(live_text).get("status") == "live" else None
    diff = git("diff", f"{live}..{sha}", "--", report, root=root) if live else "(no live version yet)\n"
    (out / "diff_vs_last_live.patch").write_text(diff)
    study = str(Path(report).parents[2])
    values = []
    for commit in [c for c in (live, sha) if c]:
        for c in frontmatter(show(commit, report, root)).get("claims") or []:
            path, _, ptr = str(c.get("pointer", "")).partition("#")
            try:
                v = resolve(json.loads(show(commit, f"{study}/{path}", root) or "null"), ptr)
            except (KeyError, IndexError, TypeError, ValueError):
                v = "(does not resolve)"
            values.append({"commit": commit[:7], "id": c.get("id"), "pointer": c.get("pointer"), "value": v})
    (out / "claim_values.json").write_text(json.dumps(values, indent=1, default=str) + "\n")
    (out / "brief.txt").write_text(BRIEF.format(rubric=rubric, rubric_version=rubric_version, sha=sha,
                                                pinned=pinned, report=report, live=live[:7] if live else "none",
                                                out=out))


# -- record inputs --------------------------------------------------------------------------------
PATHLIKE = re.compile(r"[\w./-]+\.(?:json|csv|svg|md|py|ya?ml|txt|tsv)\b")


def inputs(report: str, response: str, root: Path = REPO) -> list[str]:
    """The claims' JSON files and every existing file the response cites (repo- or study-relative)."""
    study = Path(report).parents[2]
    found: set[str] = set()
    for c in frontmatter((root / report).read_text()).get("claims") or []:
        found.add(str(study / str(c.get("pointer", "")).partition("#")[0]))
    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            for tok in PATHLIKE.findall(x):
                tok = tok.lstrip("./")
                for cand in (tok, str(study / tok), str(study / "analysis" / tok)):
                    if (root / cand).is_file():
                        found.add(cand)
                        break
    walk(response_json(response))
    return sorted(f for f in found if (root / f).is_file() and f != report)


# -- comment --------------------------------------------------------------------------------------
def badge(level: str) -> str:
    lv = level.lower()
    return (f'<picture><source media="(prefers-color-scheme: dark)" srcset="{BADGE.format(level=lv, theme="dark")}.svg">'
            f'<img src="{BADGE.format(level=lv, theme="light")}.png" alt="{level} severity" height="18" align="texttop"></picture>')


def light(counts: dict) -> str:
    """🟢 no finding · 🟡 Low only · 🔴 any Medium or High (someone must decide)."""
    if counts.get("High") or counts.get("Medium"):
        return "🔴"
    return "🟡" if counts.get("Low") else "🟢"


def comment(report: str, response: str, record: str, run_url: str | None = None) -> str:
    resp = response_json(response)
    found = [e for e in entries(resp) if e.get("severity") in SEVERITIES]
    per_item = {i: {s: 0 for s in SEVERITIES} for i in ITEMS}
    for e in found:
        if e.get("item") in per_item:
            per_item[e["item"]][e["severity"]] += 1
    total = {s: sum(per_item[i][s] for i in ITEMS) for s in SEVERITIES}
    verdicts: dict[str, int] = {}
    for c in resp.get("claims") or []:
        if isinstance(c, dict) and c.get("item", "C1") == "C1":
            verdicts[str(c.get("verdict"))] = verdicts.get(str(c.get("verdict")), 0) + 1
    head = light(total)
    lines = [f"### {head} Claims check — `{report}`", "",
             " · ".join(f"{total[s]} {s}" for s in SEVERITIES) + " · claims: " +
             (", ".join(f"{n} {v}" for v, n in sorted(verdicts.items())) or "none"), "",
             "| Check | What it checks | Result |", "|---|---|---|"]
    for i in ITEMS:
        n = per_item[i]
        detail = ", ".join(f"{n[s]} {s}" for s in SEVERITIES if n[s])
        lines.append(f"| {i} | {ITEM_NAMES[i]} | {(light(n) + ' ' + detail).strip()} |")
    lines += ["", "🟢 no finding · 🟡 Low only · 🔴 any Medium or High (someone must decide)", ""]
    if found:
        lines += ["<details open><summary><strong>Findings</strong></summary>", ""]
        order = {s: k for k, s in enumerate(SEVERITIES)}
        for e in sorted(found, key=lambda e: (order[e["severity"]], ITEMS.index(e["item"]) if e.get("item") in ITEMS else 99)):
            where = e.get("id") or e.get("claim") or (f"line {e['line']}" if e.get("line") else "")
            text = e.get("why") or e.get("note") or e.get("text") or ""
            lines.append(f"- {badge(e['severity'])} **{e.get('item', '?')}** {where}: {text}".rstrip())
        lines += ["", "</details>", ""]
    lines.append(f"Record: `{record}`. Answer every finding in its Responses section; fix High and Medium, "
                 "then add the label again for one re-run.")
    if run_url:
        lines.append(f"Run: {run_url}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("targets"); t.add_argument("--base", required=True)
    r = sub.add_parser("rounds"); r.add_argument("--base", required=True); r.add_argument("--report", required=True)
    p = sub.add_parser("prepare")
    for k in ("--base", "--report", "--out", "--rubric", "--rubric-version"):
        p.add_argument(k, required=True)
    i = sub.add_parser("inputs")
    for k in ("--report", "--response", "--out"):
        i.add_argument(k, required=True)
    c = sub.add_parser("comment")
    for k in ("--report", "--response", "--record"):
        c.add_argument(k, required=True)
    c.add_argument("--run-url")
    a = ap.parse_args(argv)
    if a.cmd == "targets":
        print("\n".join(targets(a.base)))
    elif a.cmd == "rounds":
        n = rounds(a.base, a.report)
        print(n)
        return 1 if n >= MAX_ROUNDS else 0
    elif a.cmd == "prepare":
        prepare(a.base, a.report, Path(a.out), a.rubric, a.rubric_version)
    elif a.cmd == "inputs":
        Path(a.out).write_text("\n".join(inputs(a.report, Path(a.response).read_text())) + "\n")
    elif a.cmd == "comment":
        print(comment(a.report, Path(a.response).read_text(), a.record, a.run_url), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
