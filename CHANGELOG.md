# Changelog

## 1.0.0 — 2026-12-17

Initial release.

- Four chunking strategies (sentence, paragraph, heading, fixed) with overlap
  and stable `<docId>#<n>` chunk ids.
- BM25, TF-IDF cosine and hybrid ranking, with optional MMR diversification
  and one-chunk-per-document dedupe.
- Labelled evaluation: recall@k, precision@k, MRR, nDCG@k (graded relevance),
  hit rate, and the list of failing queries with what was missed.
- Configuration sweep over 16 default chunking/ranking combinations, ranked
  by nDCG, with Markdown and HTML reports.
- Cited context packs that fit a token budget, and extractive answers that
  only quote sentences present in the corpus.
- CLI, local web studio (127.0.0.1), MCP stdio server (6 tools), SKILL.md.
- Zero dependencies; Node.js 18+.
