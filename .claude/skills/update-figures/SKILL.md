---
name: update-figures
description: Regenerate CutWorld result figures from benchmark results and swap them into the MTech report and the presentation. Use when results change, when asked to update or redraw plots, or to sync figures between paper/mtech_report.tex and paper/MTP_Presentation_updated.pptx.
---

# Update result figures

## 1. Pick the source

- **Raw results available** (`results/**/*.jsonl`, committed with `git add -f`):
  per-run figures with
  ```bash
  PYTHONPATH=. python paper/make_report_plots.py <medium.jsonl> <medium_ref.jsonl> \
      <hard.jsonl> <hard_ref.jsonl> --out paper/
  ```
  → `plot1_gap_vs_nodes`, `plot2_gap_by_method`, `plot3_anytime_gap` (.png/.pdf).
- **Only table means available**: `python paper/make_summary_plots.py --out paper/`
  → `fig_primal_gap_by_method`, `fig_nodes_vs_proven_gap`. Its numbers are
  hard-coded from `docs/PROJECT_STATE.md` §2 — update the `MEDIUM`/`HARD`
  lists there first if the tables changed.

Never plot from the old preliminary benchmark: its "solved" results are invalid.

## 2. Check every figure

Open each PNG and look for label collisions, clipped text, wrong axis ranges
and legend overlap. Fix label offsets in the script and regenerate until clean.
Numbers in figures must match the tables in the report exactly.

## 3. Report (`paper/mtech_report.tex`)

- Figures are referenced from the Results / Discussion sections; replace the
  `\includegraphics` targets and keep captions accurate (equal-time comparison,
  every run hit the limit, SCIP node counts not comparable).
- LaTeX is not installed in the cloud environment: say the user must compile
  locally, and check the edit by reading the surrounding source (balanced
  braces, existing `\label`s still referenced).

## 4. Presentation (`paper/MTP_Presentation_updated.pptx`)

- Load the `pptx` skill first and follow its editing workflow.
- Result plots are on the "Results" slides after the tables. Replace the
  picture in place (same box, aspect ratio kept, alt text set), update the
  subtitle and caption text, keep Times New Roman captions at the deck's sizes.
- Validate with the skill's `validate.py --original`, render the changed slides
  to images and inspect them before finishing.

## 5. Finish

Commit the scripts, figures, report and deck together, and note the change in
the `docs/PROJECT_STATE.md` session log.
