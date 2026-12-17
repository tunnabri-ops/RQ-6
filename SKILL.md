# RQ-6 — agent skill

Use RQ-6 when a user is building or tuning retrieval (RAG) and needs evidence
instead of guesses about chunk size, overlap, chunking strategy, or ranking
method. It runs fully offline with zero dependencies (Node.js 18+).

## Fastest path

```bash
npm run demo    # sweep 16 configurations over the bundled example
npm test        # 24 tests
npm start       # web studio on http://127.0.0.1:4173
```

## With the user's corpus

1. Shape the corpus as `[{ "id": "...", "title": "...", "text": "..." }]`.
   Ids must be stable — citations and eval sets point at them.
2. Shape the eval set as `[{ "query": "...", "relevant": ["doc-id"] }]`, or
   graded: `"relevant": { "doc-id": 2, "other": 1 }`. CSV with
   `query,relevant` columns (`;`-separated ids) also works.
3. Validate first, then sweep:

```bash
node src/cli.js validate corpus.json eval.json
node src/cli.js sweep corpus.json eval.json
node src/cli.js eval corpus.json eval.json --strategy heading --size 800
```

4. Report the best configuration **and** the failing queries. A configuration
   that wins on nDCG but fails the user's most important question is not the
   winner; say so.

## MCP

`node src/mcp.js` speaks MCP over stdio with six tools: `rq6_search`,
`rq6_answer`, `rq6_evaluate`, `rq6_sweep`, `rq6_chunk`, `rq6_validate`.
Documents and eval sets are passed in the tool call; nothing is stored.

## Rules

- Never present demo-corpus numbers as evidence about the user's corpus.
- State the limits plainly: keyword/TF-IDF ranking only (no embeddings),
  token counts estimated at ~4 chars/token, in-memory index, English
  stopwords, metrics only as good as the labelled set.
- Extractive answers quote the corpus verbatim with citations. If RQ-6 says
  no passage matches, do not fill the gap from your own knowledge and call
  it retrieved.
- Do not send the user's corpus anywhere. RQ-6 makes no network calls; keep
  it that way.
