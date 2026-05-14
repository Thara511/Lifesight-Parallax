# LifeX consolidation — 2026-05-13

## Why this file exists

Work on this repo had been spread across **two local clones** and **multiple
Claude chats**. This commit consolidates everything into a single working tree
on a single branch.

## Sources merged

| Source | What it contained | Where it went |
|---|---|---|
| `/tmp/lifex` (branch `fix/logic-cleanup`, uncommitted) | Phase 1 logic fixes (5 items) + Phase 2 market-design feature + in-progress download-bytes stashing | Commit `74acb28` "Phase 1+2: logic fixes + market design feature" |
| `~/CLAUDE/lifex` (branch `feat/parallax-rebrand`, uncommitted) | EDA panel diagnostics + conformal-inference SCM UI cost knobs + result-page EDA display | Commit `1016b6e` "WIP: EDA + conformal SCM UI knobs (from another chat)" on branch `wip/eda-conformal`, then merged into `fix/logic-cleanup` as `bc7e5eb` |

## Final state

- **Single source of truth:** `/Users/tharanairsatheesh/CLAUDE/lifex`
- **Working branch:** `fix/logic-cleanup`
- **Branch graph:**
  ```
  bc7e5eb (HEAD -> fix/logic-cleanup)  Merge wip/eda-conformal
  ├── 1016b6e (wip/eda-conformal)      WIP: EDA + conformal SCM UI knobs
  └── 74acb28                          Phase 1+2: logic fixes + market design
      cb34e6f (origin/main, main)      Merge PR #2 feat/parallax-rebrand
  ```
- **`/tmp/lifex`** retained read-only as belt-and-suspenders, but **do not edit
  there**. All future work happens in `~/CLAUDE/lifex`.
- **Backups:** `/Users/tharanairsatheesh/CLAUDE/lifex-consolidation-backup/`
  (tarballs of both trees at consolidation time).

## Conflict resolution log

Only one conflict during the merge — `web/app.py`, around line 893, where both
sides inserted independent code at the same anchor inside `run_lifex_on_csv`
(right after `per_market_estimates` and before `meta = {...}`).

- **HEAD side (Phase 1+2):** added html/csv export-byte stashing for the
  pending `/download/*` route handlers.
- **WIP side (EDA):** added a `compute_eda(...)` call with diagnostic
  flag fall-back.

Both blocks are independent → kept BOTH, back-to-back. The resulting `meta`
dict carries `_html_bytes`, `_csv_bytes`, and `eda` keys. Smoke tests pass
(`tests/test_smoke.py` 2/2) and `GET /` + `GET /design` return 200.

## Outstanding work (carried over from the handoff)

1. ~~Finish download routes.~~ ✓ Done in commit `0917cf1`. Three handlers
   wired (`download_report` / `download_json` / `download_csv`), end-to-end
   tested on a synthetic panel, and the three action buttons restored on
   `result.html`.
1a. ~~Colab notebook of Parallax.~~ ✓ Added `examples/Parallax_Colab.ipynb` —
   widget-driven port of the Flask UI (upload/sample → column map → market
   picker → run → plot + downloads). Smoke-tested on the synthetic blackout
   (median lift 9.67 % vs truth 10 %). README has a "Run in Google Colab"
   subsection linking to it.
2. **Branch split decision.** `fix/logic-cleanup` currently carries Phase 1
   (logic fixes) + Phase 2 (market design) + EDA + conformal UI. Consider
   splitting into separate PRs for cleanliness, or ship as one.
3. **Push.** Per the saved memory (originally an ls4x rule), never push
   without explicit user confirmation. `fix/logic-cleanup` is local-only.
4. **`web/ranking.py` shim.** Duplicates ensemble-filtering logic that now
   lives natively in `TriangulatedResult`. Result page still routes through
   the shim. Either remove the shim and migrate `result.html` to read native
   fields, or leave for back-compat.
5. **SCMDiagnostics on result page.** Currently only shown on the Design
   page. Could surface fit quality + heteroskedasticity flags on the Measure
   result page alongside the lift estimate.

## Rules going forward

- All edits in `/Users/tharanairsatheesh/CLAUDE/lifex`. `/tmp/lifex` is frozen.
- Never push to remote without explicit user confirmation.
- Use one Claude chat at a time for this repo; otherwise expect another
  consolidation exercise.
