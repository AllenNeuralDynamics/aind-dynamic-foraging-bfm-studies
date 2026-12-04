"""scripts/claims_check_ci.py: the helpers around the claims-check Action (studies#167)."""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "studies" / "util"))
import _meta  # noqa: E402
import claims_check  # noqa: E402
import claims_check_ci as ci  # noqa: E402

STUDY = "studies/12-gru-example"
REPORT = f"{STUDY}/analysis/reports/r2-fit.md"
TEXT = textwrap.dedent("""\
    ---
    schema_version: 2
    id: r2
    status: draft
    claims:
      - {id: F1, text: "The fit improves.", pointer: "analysis/fit.json#/delta/mean"}
    ---
    # r2 — The fit improves
    """)
RESPONSE = "```json\n" + json.dumps({
    "claims": [{"id": "F1", "verdict": "supported", "evidence_pointer": "analysis/fit.json#/delta/mean",
                "item": "C1", "severity": None},
               {"id": "F1", "verdict": "supported", "item": "C8", "severity": "Medium", "note": "no CHANGELOG entry"}],
    "producer_traces": [{"claim": "F1", "producer": "analysis/produce.py:12", "matches": "true",
                         "item": "C0", "severity": None}],
    "unsourced_numbers": [{"line": 9, "text": "0.4", "why": "in no cited JSON", "item": "C3", "severity": "High"}],
    "stale_sentences": [{"line": 3, "why": "old date", "item": "C4", "severity": "Low"}]}) + "\n```\n\nSummary.\n"


def git(cwd, *args):
    env = {k: v for k, v in os.environ.items() if k not in _meta._GIT_DISCOVERY_VARS}
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, env=env)


class Repo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for rel, text in {f"{REPORT}": TEXT, f"{STUDY}/analysis/fit.json": '{"delta": {"mean": 0.7}}',
                          f"{STUDY}/analysis/produce.py": "print(1)\n", "README.md": "x\n"}.items():
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text(text)
        git(self.root, "init", "-q", "-b", "main")
        self.commit()
        git(self.root, "checkout", "-q", "-b", "pr")

    def tearDown(self):
        self.tmp.cleanup()

    def commit(self):
        git(self.root, "add", "-A")
        git(self.root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x", "--allow-empty")

    def record(self):
        return claims_check.write_record(self.root / STUDY, self.root / REPORT,
                                         inputs=[self.root / STUDY / "analysis/fit.json"],
                                         rubric_version="claims-check/3 @ 31fc2dd", model="m", prompt="p",
                                         response=RESPONSE, responses="-", date="2026-12-04", root=self.root)


class TargetsAndRounds(Repo):
    def test_only_reports_in_touched_studies_without_a_current_record(self):
        self.assertEqual(ci.targets("main", self.root), [])              # PR touches nothing
        (self.root / REPORT).write_text(TEXT + "\nMore text.\n")
        self.commit()
        self.assertEqual(ci.targets("main", self.root), [REPORT])        # no record yet
        self.record()
        self.commit()
        self.assertEqual(ci.targets("main", self.root), [])              # record is current
        (self.root / REPORT).write_text(TEXT + "\nChanged again.\n")
        self.commit()
        self.assertEqual(ci.targets("main", self.root), [REPORT])        # record went stale

    def test_rounds_count_records_this_pr_added(self):
        self.assertEqual(ci.rounds("main", REPORT, self.root), 0)
        self.record(); self.record()
        self.commit()
        self.assertEqual(ci.rounds("main", REPORT, self.root), 2)


class Prepare(Repo):
    def test_pinned_tree_has_no_git_and_draft_has_no_live_diff(self):
        out = self.root.parent / (self.root.name + "-out")
        ci.prepare("main", REPORT, out, "/r.md", "claims-check/3 @ x", self.root)
        self.assertTrue((out / "pinned" / REPORT).is_file())
        self.assertFalse((out / "pinned" / ".git").exists())
        self.assertIn("no live version", (out / "diff_vs_last_live.patch").read_text())
        values = json.loads((out / "claim_values.json").read_text())
        self.assertEqual([v["value"] for v in values], [0.7])
        self.assertIn(str(out / "response.md"), (out / "brief.txt").read_text())


class InputsAndComment(Repo):
    def test_inputs_are_claim_json_and_cited_files_only(self):
        got = ci.inputs(REPORT, RESPONSE, self.root)
        self.assertEqual(got, [f"{STUDY}/analysis/fit.json", f"{STUDY}/analysis/produce.py"])

    def test_scorecard_lights_and_badges(self):
        md = ci.comment(REPORT, RESPONSE, "rec.md")
        self.assertIn("### 🔴 Claims check", md)
        self.assertIn("1 High · 1 Medium · 1 Low", md)
        self.assertIn("| C0 | Claim value traced to its producer line | 🟢 |", md)
        self.assertIn("| C3 | Prose numbers have a source | 🔴 1 High |", md)
        self.assertIn("| C4 | No stale text | 🟡 1 Low |", md)
        self.assertIn('alt="High severity"', md)
        self.assertLess(md.index('alt="High severity"'), md.index('alt="Low severity"'))   # most severe first
        self.assertIn("claims: 1 supported", md)                       # the C8 entry is a finding, not a verdict


if __name__ == "__main__":
    unittest.main()
