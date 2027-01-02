---
name: lit-review
description: Research a topic relevant to CutWorld (learned branching, primal heuristics, neural diving, world models for optimisation, baselines such as GCNN or PlanB&B) and save a cited summary to docs/research/. Use when asked to research, survey, compare with, or find related work.
---

# Literature review

Topic: the user's argument. If it is vague, pick the narrowest reading that
serves the current plan in `docs/PROJECT_STATE.md` §6 and state it.

## 1. Scope

Write 3–6 concrete questions first, e.g. "What does PlanB&B plan over, and on
which benchmarks?", "Which learned primal heuristics avoid LP solves?",
"What baselines and metrics do these papers report?". Always include:
how it relates to CutWorld (encoder, latent dynamics, imagined diving) and
what it means for our next experiment.

## 2. Research

- Use the `anthropic-skills:deep-research` skill for broad topics; for one or
  two papers, read them directly (arXiv abstract pages, OpenReview,
  proceedings).
- Prefer primary sources. Record for each paper: authors, year, venue, link,
  problem classes, method in two lines, baselines, metrics, headline result,
  code availability.
- Do not invent papers, numbers or citations. If a claim can't be traced to
  a source, leave it out or mark it unverified.
- Run in the background when the user is doing other work.

## 3. Write `docs/research/<topic-slug>.md`

```
# <Topic>
Date: <YYYY-MM-DD> · Questions: <list>

## Summary (5 bullets max)
## Papers
| Paper | Year/venue | Method | Benchmarks | Baselines | Key result | Code |
## Relevance to CutWorld
## Implications for our plan   (concrete: baseline to add, metric to report, risk)
## Sources                     (full links)
```

Keep it short and scannable. Commit the file and add one line to the session
log in `docs/PROJECT_STATE.md`. If a source belongs in the report or preprint
bibliography, give a BibTeX entry built only from the verified source page.
