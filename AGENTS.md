# Gezegen Avcısı (TESS Planet Hunter) — Workspace Rules

## Session Startup Protocol (New or Compacted Chats)
- At the start of every new or `/compact` conversation in this repository, read `journal/STORY_INDEX.md` before taking action or summarizing project state.
- Treat `journal/STORY_INDEX.md` as the chronological map of milestones, major findings, failures, Cosmic Curiosities, and archived figures.

## Story & Visual Archive Discipline
- Whenever the project reaches a notable milestone (e.g., a Sunday hunt, pipeline version release, post-mortem audit, benchmark breakthrough, confirmed recovery, or CTOI candidate), append a concise dated entry to `journal/STORY_INDEX.md` linking the relevant commit/docs/figures.
- Whenever a meaningful plot, contact sheet, benchmark chart, diagnostic sheet, or figure is generated for analysis, storytelling, or publication:
  1. Copy or save a clean, persistently named copy under `journal/figures/` using the convention `YYYYMMDD_<slug>.png` (never overwrite previous figures; do not leave the only copy in gitignored folders like `docs/review_pages/` or temporary directories).
  2. Register the figure in `journal/STORY_INDEX.md` with date, filename, one-line context/takeaway, and related TIC ID or pipeline version.
- Never delete historical entries or archived figures under `journal/`; honest documentation of both wins and failures is a core project principle.
- `journal/` is local-only and gitignored (personal story archive) — never stage, commit, or push `journal/STORY_INDEX.md` or `journal/figures/` to the public repository.
