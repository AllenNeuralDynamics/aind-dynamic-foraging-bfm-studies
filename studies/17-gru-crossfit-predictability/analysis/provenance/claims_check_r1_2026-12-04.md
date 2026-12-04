---
schema_version: 1
report: analysis/reports/r1-cv-predictability.md
checked_on: '2026-12-04'
content_digest: 218e8409a8d9e01a2e6fcb9aaaefa01f45ef45800ee7b7097866589ccbdb5902
inputs:
  studies/17-gru-crossfit-predictability/analysis/cv_headline.json: e2042214d8b43b07e5d48fbed800d4a678eee55f63bbd286ed9b2d1688fb0ae9
  studies/17-gru-crossfit-predictability/analysis/fig_cv_headline.svg: 65c54afbff077fc9f94449cc01e28a3cbdadf40f32468d2c059cbcd1fd7c2a25
  studies/17-gru-crossfit-predictability/analysis/fig_cv_ignore_split.svg: b1e59d0942d29b34345ddf89996b99004648cbf1082636f3402bdfa70cb635c5
  studies/17-gru-crossfit-predictability/analysis/fig_cv_map.svg: 700d458526412b15234fbb8a981d4deeca413c8d091af1c80ea5d75044b8882b
  studies/17-gru-crossfit-predictability/analysis/gru_map_index.json: 79f042681ae3ad68261eceb31993b77cb2993e0b508f21ae3839b6e806d4f0c4
  studies/17-gru-crossfit-predictability/analysis/ignore_split.json: 8ed0978fab63276f219c9c34c8680eb515bb1eed7999cad9ff095b16ac82cce7
  studies/17-gru-crossfit-predictability/analysis/r1_cv_predictability.json: 3be0d943b80062f25c46d5d6b741b8279331f70a46a63671af858ec2fb9d16eb
  studies/17-gru-crossfit-predictability/analysis/scores.json: 213665f01e16969b18f8bab743d675906589ad829089cc426ae103c9888cfce6
  studies/17-gru-crossfit-predictability/reference/roles.csv: 9ba14be8b154d9ed7fececac2dc8f04f9360480ce4bab28b3c675e819b46e198
context:
  studies/17-gru-crossfit-predictability/PLAN.md: 36eaff45e2271bbc4e7d50498de37ab20f1f2b8559a6a06e305db5055b036959
code:
  studies/17-gru-crossfit-predictability/analysis/cv_fold_spread.py: 2709d176f3ec73a20b20bcae34f171f069a0e52221d09e73b0cd52ddbfba996c
  studies/17-gru-crossfit-predictability/analysis/cv_headline.py: 6892777cf7048173059b64114c5e2c2b7772551591e5627ae450d25ae4bc81c5
  studies/17-gru-crossfit-predictability/analysis/cv_ignore_split.py: 6443a74c505a151f707813854ad73a64ffc0664a3ce61a16dfaf9d2f5e1f7bb9
  studies/17-gru-crossfit-predictability/analysis/freeze_ignore_split.py: adc1de543c55cf5b49747c4f0604b6cf27a71de7835d99f365a526f93b2b2637
  studies/17-gru-crossfit-predictability/analysis/freeze_scoring.py: ab431c62bb5ca2bceea4446744bc57741fb1622b48c8f4692da42feb0264b1be
  studies/17-gru-crossfit-predictability/analysis/r1_cv_predictability.py: cf2040827e55586fe90c1d157de79fa579347327bc244f4a2993a3ed6fc6ffc9
  studies/util/references.py: f115fc413cf9d3087c3ad673558a6ffcf8864d840f176ca780002c7395963882
rubric_version: claims-check/3 @ 31fc2ddda2a15d7cb4aa5f5ca8fd710361c1d9e1
model: claude-opus-5-5, effort high (general-purpose agent, read-only)
prompt_sha256: f558ce6998c325300af90c3c7d5dc45c4464cf680af13a455e6ea8a417fd9df7
response_sha256: d2d880cce6786fd0e702ac78567ec11c7f99c926793478aca666097933915906
severity_counts:
  High: 0
  Medium: 1
  Low: 5
---
# Claims check — r1, 2026-12-04

The record describes the report; it never feeds the frontmatter, INDEX or README (ADR 0003).

## Prompt given to the reviewer

~~~~text
You are the claims check for a study report. Your instructions are the rubric file below; read it first and follow it exactly.

Rubric: /home/han.hou/.claude/plugins/cache/aind-behavior-foundation-model/aind-behavior-foundation-model-skills/0.17.1/skills/posthoc-reporting/references/claims-check-rubric.md
rubric_version to record: `claims-check/3 @ 31fc2ddda2a15d7cb4aa5f5ca8fd710361c1d9e1`

Read-only checkout pinned to the report's commit (a detached git worktree; do not fetch, do not read any other ref or commit except the last-live diff named below):
  /home/han.hou/code/wt/s17-cc6-ro    (studies commit d056c6cd1b90c5ac849d3832bd8d8cd92aa45d32)
Read only files in this tree. Use read-only tools (Read, Grep, Glob, and read-only Bash such as cat, sha256sum, python3 -c to resolve JSON pointers or compute digests). Do not edit, create or commit anything, and do not run producers.

The one file you may write: /allen/aind/scratch/han.hou/s17_scoring/claims_check/run6_response.md
Write the rubric's JSON and then the markdown summary there, and nothing anywhere else. Then reply with only that path and one line of counts (claims by verdict; findings by severity).

Starting points (paths relative to the checkout root):
- The report: studies/17-gru-crossfit-predictability/analysis/reports/r1-cv-predictability.md (status: live).
- Its last live version is commit 0cdd9ef. The diff is `git -C /home/han.hou/code/wt/s17-cc6-ro diff 0cdd9ef..d056c6c -- studies/17-gru-crossfit-predictability/analysis/reports/r1-cv-predictability.md` (you may run exactly this command). It relabels claim ids F1–F4 to Claim1–Claim4, result headings to `### Claim k`, prose citations to "Claim k", supplementary headings to `### Supp. k`, and the methods block's "Supplementary S2" to "Supp. 2".
- Claim values (last live id → current id; values identical at 0cdd9ef and d056c6c):
  F1 → Claim1 analysis/r1_cv_predictability.json#/f1/gain_full/mean = 0.01225049837582226
  F2 → Claim2 analysis/r1_cv_predictability.json#/f2/passA_passB_r = 0.9605310526137287
  F3 → Claim3 analysis/r1_cv_predictability.json#/f3/first_after_ignore/share_of_loglik_gain = 1.1789019465534636
  F4 → Claim4 analysis/r1_cv_predictability.json#/f4/verdict = "within which-mice sampling"
Follow every reference the report makes yourself: its JSON, figures, producers and the helpers they import, frozen inputs, upstream reports and source JSONs.

Not evidence (per the rubric's guards): earlier claims-check records under studies/17-gru-crossfit-predictability/analysis/provenance/claims_check_*.md, commit messages, PR threads, git log text, notes. The study CHANGELOG.md is a list of claims to check, not evidence (C8 still checks whether the changed claims have an entry).

Note on structure, so you do not flag it as a defect: the report keeps the 8 required sections and adds a `## Supplementary` section (Supp. 1–4: validation and housekeeping) between Results and What it means; the skeleton rules allow extra `##` sections there. Report labels follow the repository's current rule (schemas/README.md, report frontmatter v2: claim ids Claim<k>, results headed `### Claim k`, supplementary `### Supp. k`, figures numbered by their own captions).
~~~~

## Reviewer's response

~~~~text
```json
{
  "report": "studies/17-gru-crossfit-predictability/analysis/reports/r1-cv-predictability.md",
  "report_digest": "56d8b745ab63006c2ca75a352762072339ad468ac530054ed72d5539c73dabc1",
  "inputs_digest": "5f9c8fbf0b8391d35c7079226157804f5b10af05582fb306357cdb0f0c68c667",
  "rubric_version": "claims-check/3 @ 31fc2ddda2a15d7cb4aa5f5ca8fd710361c1d9e1",
  "model": "claude-opus-5-5, effort high",
  "commit": "d056c6cd1b90c5ac849d3832bd8d8cd92aa45d32",
  "claims": [
    {"id": "Claim1", "verdict": "supported",
     "evidence_pointer": "analysis/r1_cv_predictability.json#/f1/gain_full/mean = 0.01225049837582226 (sem 0.0007289407558125877, n_folds 5); #/f1/gain_full_per_fold (test 0.01399, pool_1 0.01177, pool_2 0.01079, pool_3 0.01074, pool_4 0.01397); #/f1/n_folds_full_gain_positive = 5",
     "note": "+0.0123 ± 0.0007 (mean ± SEM, n = 5 folds) matches the pointer. All 5 per-fold gains are > 0, so 'in all 5 folds' holds. The per-fold curves in cv_headline.json#/per_fold also rise at every step of D in every fold, so the heading 'rises with training mice in every fold' (line 107) holds too. Fig. 1b (fig_cv_headline.svg) and the result-1 table (line 120: +0.0123 ± 0.00073) agree. The interval excludes 0. Value unchanged from the last-live F1; the diff only relabels the id.",
     "item": "C1", "severity": null},
    {"id": "Claim2", "verdict": "supported",
     "evidence_pointer": "analysis/r1_cv_predictability.json#/f2/passA_passB_r = 0.9605310526137287; #/f2/per_mouse/p5 = 0.62327, #/f2/per_mouse/p95 = 0.82473; #/f2/n_mice = 763",
     "note": "Recomputed from analysis/scores.json (full-size 3-way seed-0 fold models, both passes): p5 0.623266, p95 0.824730, Pearson r (pass A vs pass B per mouse) 0.960531, n = 763, all exact. 'Interleaved halves' checked in reference/roles.csv: for all 763 mice the fit/score roles alternate in session-id (date) order. Fig. 2a title 'r = 0.96' (fig_cv_map.svg) agrees. Value unchanged from the last-live F2.",
     "item": "C1", "severity": null},
    {"id": "Claim3", "verdict": "supported",
     "evidence_pointer": "analysis/r1_cv_predictability.json#/f3/first_after_ignore/share_of_loglik_gain = 1.1789019465534636; #/f3/first_after_ignore/share_of_trials = 0.04452; #/f3/first_after_ignore/diff_mean = 0.03369 (sem 0.00037); #/f3/diff_mean = 0.0016224 (sem 0.0001058); #/f3/n_folds_3way_higher = 5; #/f3/n_mice = 760",
     "note": "118%, 4.5%, +0.034, +0.0016 ± 0.0001 and 5 of 5 folds all match the JSON. The ignore_split.json per-fold totals equal the scores.json sums over each fold's 2-way-scored mice exactly (trial counts and both models' ll sums), so the split covers the same 760 mice. The 2-way GRU's 3 missing test mice explain 760. Fig. 3a title '+0.0016 ± 0.0001 (5 of 5 folds higher)' and Fig. 3c (fig_cv_ignore_split.svg) agree. Value unchanged from the last-live F3.",
     "item": "C1", "severity": null},
    {"id": "Claim4", "verdict": "supported",
     "evidence_pointer": "analysis/r1_cv_predictability.json#/f4/verdict = 'within which-mice sampling'; #/f4/real_sd = 0.002861; #/f4/perm_sd_median = 0.006136; #/f4/perm_sd_ci95 = [0.00239, 0.01113]; #/f4/p_sd_ge_real = 0.9526; #/f4/stratified_pool/p_sd_ge_real = 0.8128; #/f4/test_minus_all = -0.002448; #/f4/test_offset_ci95 = [-0.01179, 0.01160]; #/f4/test_offset_p = 0.6858",
     "note": "Recomputed real_sd 0.0028613, pool real_sd 0.0029083 and test − all −0.0024478 from scores.json; the permutation nulls were not rerun (no producer runs allowed). The verdict is a non-rejection (r1_cv_predictability.py:101-102, P >= 0.05). The claim says only that the observed spread lies within the null distribution. The real SD is inside the null's 95% range and below its median, so the claim does not say there is no model effect. Lines 284-285 and 316-317 say that a small model or platform effect is not ruled out. Fig. 5 titles (fold SD = 0.0029; median 0.0061, P = 0.95; median 0.0046, P = 0.81) agree. Value unchanged from the last-live F4.",
     "item": "C1", "severity": null}
  ],
  "producer_traces": [
    {"claim": "Claim1", "producer": "studies/17-gru-crossfit-predictability/analysis/cv_headline.py:166,175-176 (copied by r1_cv_predictability.py:72)", "matches": "true",
     "note": "Per fold, gain = fold value at D minus fold value at D = 10 (line 166). Fold values come from fold_value() (lines 49-56): exp(Σ ll_lr_sum / Σ n_engaged) over both passes and the fold's held-out mice, 3-way seed 0 only (line 122). The mean and SEM (ddof = 1) over the 5 folds are at line 175. This is the named estimand: trial-pooled, L/R on engaged trials, within-fold, n = 5 folds. The per-trial L/R rescaling itself (ll_lr) is computed in the wrapper and frozen from /allen scratch by freeze_scoring.py:73, outside this tree; CONTEXT.md#metric-lr-likelihood-engaged defines it as rescaled over left and right.",
     "item": "C0", "severity": null},
    {"claim": "Claim2", "producer": "studies/17-gru-crossfit-predictability/analysis/cv_headline.py:84-87,101 (copied by r1_cv_predictability.py:81); percentiles r1_cv_predictability.py:52-60,77-79", "matches": "true",
     "note": "Pearson r between per-mouse pass-A and pass-B values (per_mouse(..., 'A'/'B'), lines 63-71), pooled over the 5 full-size seed-0 3-way fold models, n = 763 mice. The percentiles are np.percentile over per-mouse values with both passes pooled. Same quantities and n as the claim; recomputed exactly.",
     "item": "C0", "severity": null},
    {"claim": "Claim3", "producer": "studies/17-gru-crossfit-predictability/analysis/cv_ignore_split.py:52-61 (copied by r1_cv_predictability.py:88-89); trial join freeze_ignore_split.py:52-59", "matches": "true",
     "note": "share_of_loglik_gain = Σ over folds of (ll3 − ll2) in bin k = 1, divided by the same sum over all bins (line 61). It is taken over scored engaged trials that both models predict (inner join on session_id and trial, freeze_ignore_split.py:53), both passes. This is the 'share of the summed log-likelihood difference' the claim names. The 'all 5 folds' value +0.0016 is cv_ignore_split.py:49-51 (per-fold 3-way − 2-way trial-pooled likelihood, mean and SEM over 5 folds). The '760 mice' comes from cv_headline.py:106 (2-way ∩ 3-way mice in scores.json), and the ignore_split totals match it exactly.",
     "item": "C0", "severity": null},
    {"claim": "Claim4", "producer": "studies/17-gru-crossfit-predictability/analysis/r1_cv_predictability.py:101-102 (verdict), from cv_fold_spread.py:52-61 (unstratified null), 77-84,92-94 (stratified pool null), 63-67,89-91 (test offset)", "matches": "true",
     "note": "The verdict is 'within which-mice sampling' when both P(null SD >= real SD) values are >= 0.05. The JSON has 0.9526 and 0.8128. The test offset's own verdict is at lines 103 and 181. The verdict string is computed from the data, not fixed (C9 passes).",
     "item": "C0", "severity": null}
  ],
  "stale_sentences": [
    {"line": 346, "text": "1. Register the per-mouse predictability map (per-trial, per-session, per-mouse) as the shared reference for study 41 and MEvolve scientist mode.",
     "why": "The map is already registered: studies/util/references.py:191-212 defines 'gru_cv_map_3way.s17_pass_a' and 'gru_cv_map_2way.s17_pass_a' (study 17, report r1, json analysis/gru_map_index.json, n_mice 763 / 760). The 'Next' item describes the state before that registration. (The registered entries are pass A only; if the item means a both-pass reference, it should say so.)",
     "item": "C4", "severity": "Low"}
  ],
  "unsourced_numbers": [],
  "missing_caveats": [
    {"claim": "Claim1, Claim3",
     "why": "The ± values are SEM over 5 folds treated as independent measurements (line 86: 'mean ± SEM over the 5 folds (n = folds ...)'; lines 102-103). The fold models are not independent: each trains on the other 4 folds (line 75, Fig. M1a; PLAN.md:25), so any two pool-fold models share most of their training mice, including all 149 test mice. Correlated fold values make the SEM over folds understate the uncertainty for a new set of training runs. The Caveats (lines 311-312) name seed and which-mice sources but not this overlap. The direction of each claim does not depend on it (5 of 5 folds positive), but the sizes '± 0.0007' and '± 0.0001' read as tighter than they are.",
     "item": "C5", "severity": "Medium"},
    {"claim": "Claim2",
     "why": "Line 84: 'A: tune on fit sessions, score on score sessions; B: swapped.' The scored trials of the two passes are disjoint, but each pass's embedding is fine-tuned on the half the other pass scores, so the pass-A and pass-B per-mouse values are not fully independent measurements. The caveat at lines 322-324 covers what is fixed within a mouse, but not this. Moved to Low: only one subject-embedding vector carries the shared data, so it is unlikely to change how a reader reads r = 0.96.",
     "item": "C5", "severity": "Low"}
  ],
  "estimand_issues": [
    {"line": 303, "text": "That range is about as wide as the whole scaling gain (Claim 1), so the check cannot rule out an offset of that size",
     "why": "The range is #/f4/test_offset_ci95 = −0.0118 to +0.0116, which is 0.0234 wide, about 1.9 times #/f1/gain_full/mean = 0.0123. Only its half-width (about ±0.012) matches the gain. The conclusion (an offset the size of the gain cannot be ruled out) is right, but the sentence compares the range's full width where the half-width is meant.",
     "item": "C6", "severity": "Low"},
    {"line": 334, "text": "The two offsets are of similar size and opposite sign (pass A scores above pass B, Fig. S1d; the test fold sits below the all-mice value, Claim 4)",
     "why": "Fig. 4 compares study 01's pass-A-only values with study 17's both-pass values, so the offset that applies is pass A minus both passes pooled, not pass A minus pass B. From scores.json, pass A − pooled on the test fold is +0.0014 (test-2way-full-s0) and +0.0012 (test-3way-full-s0). The cited A − B (+0.0030, #/supp/crosscheck/passA_minus_passB_lr_mean) is about twice that. Against the test − all offset of −0.0024 (#/f4/test_minus_all), the relevant offsets are about half as large, so 'similar size' holds only for the A − B difference cited. The caveat's conclusion ('not a clean comparison') is unchanged.",
     "item": "C6", "severity": "Low"},
    {"line": 29, "text": "the two interleaved halves of each mouse's sessions agree (Pearson r = 0.96)",
     "why": "C7: n is given (763 mice), but r has no interval. Claim 3 (line 32) is similar: '4.5% of trials carry 118% of the summed log-likelihood difference' is a share of a pooled total with no interval or per-fold spread (the per-bin likelihood difference has its SEM in the result-3 table, line 150, but the 118% share does not). Moved to Low: both are descriptive of the full scored set, and the location claim is independently carried by the per-bin difference +0.0337 ± 0.00037 (n = 5 folds).",
     "item": "C7", "severity": "Low"}
  ]
}
```

# Claims check, r1-cv-predictability (run 6, claims-check/3)

Pinned commit `d056c6c`. Last-live diff `0cdd9ef..d056c6c`: it relabels claim ids, headings and prose citations only. No claim text and no value changed. The CHANGELOG entry for 2026-12-04 covers the relabel (C8: no finding). No old labels (`F1`–`F4`, "Supplementary S") remain in the report.

**Claims (C1):** Claim1, Claim2, Claim3 and Claim4 are supported. **Producer traces (C0):** all 4 match. Claim 2, Claim 3 and the Claim 4 SDs and offset were recomputed from `scores.json`. Figure text in `fig_cv_*.svg` agrees with every claim (C2), and every figure's digest matches its producer JSON. Verdict strings are computed, not fixed (C9).

Findings:

**C4 (stale)**
- Low. Line 346: Next item 1, "Register the per-mouse predictability map ... as the shared reference for study 41 ...". It is already registered (`references.py:191-212`, `gru_cv_map_{3,2}way.s17_pass_a`).

**C5 (missing caveats)**
- Medium. Claim 1 and Claim 3: the SEM over folds treats the 5 folds as independent, but the fold models share most of their training mice (each trains on the other 4 folds). The ± values may understate the uncertainty. The directions (5/5 folds) are unaffected.
- Low. Claim 2: each pass tunes the embedding on the half the other pass scores, so the two pass values are not fully independent. The scored trials are disjoint.

**C6 (estimands)**
- Low. Line 303: "That range is about as wide as the whole scaling gain". The range is 0.0234 wide, about 1.9× the gain of 0.0123. Its half-width matches the gain.
- Low. Line 334: "The two offsets are of similar size". It cites pass A − pass B (+0.0030), but Fig. 4's comparison involves pass A − pooled (+0.0012 to +0.0014 on the test fold) against −0.0024.

**C7 (uncertainty)**
- Low. Line 29 (r = 0.96) and line 32 (118% share): n is stated but there is no interval. Both are descriptive, and the location claim rests on a per-bin difference that has an SEM.

**C3:** no unsourced numbers. "two D = 10 models on Cedar A100" and "full size on H200" are confirmed in the launch records (`scaling-folds/launch_record/d10-*-cedar`, `pool-folds/launch_record/folds-h256-beaker-nd`, `pool-folds-2way/launch_record/folds-h256-2way-t1,t2`). "about 5 times" is `#/f2/sd_over_full_gain` = 5.07, and the per-mouse mean gain (0.0124) matches the trial-pooled gain (0.0123), so the comparison holds.

Counts: claims 4 supported, 0 overstated, 0 contradicted, 0 cant_verify. Findings: 0 High, 1 Medium, 5 Low.
~~~~

## Responses to the findings

Run 6 re-checks r1 after its relabel to Claim k / Supp. k (studies#171, #172) under rubric claims-check/3. Result: 4 claims supported, 4 producer traces match; 0 High, 1 Medium, 5 Low. The relabel changed no claim's wording or number. Under "When versions stop", the Medium finding is deferred to the first author, who decides whether to keep it (that would open an r1 revision, studies#163); the Low findings are closed with reasons and the text stays as checked.

| # | Check | Severity | Finding | Response |
|---|---|---|---|---|
| 1 | C5 (Claim1, Claim3) | Medium | The ± values are SEM over 5 folds treated as independent, but the fold models share most of their training mice, so the SEM may understate the uncertainty | Deferred (#163): a caveat for the first author to keep or close; no claim's direction depends on it (Claim 1 is positive in 5 of 5 folds, Claim 3 in 5 of 5) |
| 2 | C4 | Low | Line 346: Next item 1 ("Register the per-mouse predictability map") is already done | Won't fix: done after r1 went live (studies#166, `gru_cv_map_3way` / `gru_cv_map_2way`, in the study CHANGELOG) |
| 3 | C5 (Claim2) | Low | Each pass's embedding is tuned on the half the other pass scores, so pass A and pass B values are not fully independent | Won't fix: the scored trials are disjoint and only the subject embedding is shared; the reviewer moved it to Low |
| 4 | C6 | Low | Line 303: "about as wide as the whole scaling gain" means the half-width | Won't fix: the conclusion holds; wording only (also run 5, item 2) |
| 5 | C6 | Low | Line 334: the applicable offset is pass A minus both passes (+0.0012 to +0.0014), not pass A minus pass B (+0.0030) | Won't fix: the sentence's conclusion (not a clean comparison) holds with either offset (also run 5, item 5) |
| 6 | C7 (Claim2, Claim3) | Low | Line 29: r = 0.96 has no interval; the 118% share has no interval or per-fold spread | Won't fix: both describe the full scored set (n = 763 mice; 5 folds all 0.033–0.035 at k = 1) (also run 5, items 6–7) |
