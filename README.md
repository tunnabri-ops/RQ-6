# RQ-6 — retrieval quality lab

Measure your RAG retrieval before you wire it to a model.

Most retrieval tuning is guesswork: pick a chunk size, pick an overlap, ship
it, and find out from users. RQ-6 turns that into a measurement. Give it a
corpus and a small labelled set of questions ("this question should find
these documents"), and it chunks the corpus four different ways, ranks with
BM25, TF-IDF, or a hybrid blend, and reports recall@k, precision@k, MRR,
nDCG@k and hit rate for each configuration — plus the exact queries that
failed and what they missed.

Everything runs offline on your machine. No embeddings, no API keys, no
network calls, zero npm dependencies.

## Quick start

Requires Node.js 18 or newer. There is nothing to install.

```bash
git clone https://github.com/tunnabri-ops/RQ-6.git
cd RQ-6
npm test          # 24 tests
npm run demo      # sweep 16 configurations over the bundled example corpus
npm start         # local web studio at http://127.0.0.1:4173
```

The demo sweep ranks sentence/paragraph/fixed/heading chunking at three sizes
against 15 labelled queries over 10 short documents about retrieval itself.
On that small set, larger chunks win narrowly (nDCG@5 0.998 at 1000
characters, 0.972 at 300) — which is exactly the kind of result that changes
with your documents, and why you should measure on your own set.

## Use it on your corpus

Corpus format — a JSON array of documents with stable ids:

```json
[
  { "id": "refunds", "title": "Refund policy", "text": "# Refunds\n..." },
  { "id": "shipping", "title": "Shipping", "text": "..." }
]
```

Evaluation format — questions with the documents that should answer them.
Grades are optional; higher means more relevant (used by nDCG):

```json
[
  { "query": "how long do refunds take", "relevant": ["refunds"] },
  { "query": "delivery cost and refund window", "relevant": { "shipping": 2, "refunds": 1 } }
]
```

A CSV with `query,relevant` columns also works (relevant ids separated by
`;`). Then:

```bash
node src/cli.js validate corpus.json eval.json
node src/cli.js sweep corpus.json eval.json            # ranked table, Markdown
node src/cli.js sweep corpus.json eval.json --format html > report.html
node src/cli.js eval corpus.json eval.json --strategy heading --size 800 --method bm25
node src/cli.js search corpus.json "refund window" --k 5
node src/cli.js answer corpus.json "how long do refunds take"
node src/cli.js context corpus.json "refund window" --budget 1200
node src/cli.js chunk corpus.json --strategy sentence --size 400 --overlap 60
```

## What it does

- **Chunking** — `sentence`, `paragraph`, `heading` (markdown sections; the
  heading travels with each chunk) and `fixed` windows, all with configurable
  size and overlap. Chunk ids are stable (`<docId>#<n>`), so citations and
  eval sets keep pointing at the same place across runs.
- **Ranking** — BM25 (rare terms weigh more, length-normalised), TF-IDF
  cosine, or a `hybrid` blend (`--alpha` weights BM25). Optional MMR
  diversification (`--mmr 0.7`) penalises near-duplicate chunks, and
  `--dedupe` keeps one chunk per document.
- **Evaluation** — recall@k, precision@k, MRR, nDCG@k with graded relevance,
  hit rate, and a failures list naming the missed documents per query. Only
  the first chunk of a relevant document earns nDCG gain, so small chunks
  cannot inflate the score.
- **Sweep** — 16 default configurations (4 strategies × 3 sizes, plus BM25 /
  TF-IDF / MMR / dedupe variants) ranked by nDCG, then recall, then MRR.
  Markdown and HTML reports included.
- **Context packs** — retrieved chunks assembled in rank order into a cited
  block that fits a token budget (estimated at ~4 chars/token). Chunks that
  do not fit are skipped whole, never truncated mid-sentence.
- **Extractive answers** — the corpus sentences that actually mention the
  query terms, each with its citation. No model involved, so nothing is
  invented; if no passage matches, it says so.
- **Validation** — duplicate document ids, empty text, empty queries and
  eval references to unknown documents are reported before you trust a run.
- **Local web studio** — search, cited answers and the sweep in the browser,
  bound to 127.0.0.1 only.
- **MCP server** — `node src/mcp.js` exposes six tools (`rq6_search`,
  `rq6_answer`, `rq6_evaluate`, `rq6_sweep`, `rq6_chunk`, `rq6_validate`)
  over stdio, so an AI agent can tune retrieval against a corpus you supply.
  See `SKILL.md` for agent usage notes.

## Library use

```js
const rq6 = require('./src/rq6');

const chunks = rq6.chunkCorpus(docs, { strategy: 'heading', size: 800, overlap: 100 });
const index = rq6.buildIndex(chunks);
const results = rq6.search(index, 'refund window', { method: 'hybrid', k: 5 });
const pack = rq6.contextPack(results, { budgetTokens: 1200 });

const report = rq6.sweep(docs, evalSet);
console.log(rq6.reportMarkdown(report));
```

## Honest limits

- This measures **keyword/TF-IDF retrieval**, not embedding quality. Use it
  to choose chunking and to sanity-check a corpus and eval set; a vector
  model will rank paraphrases differently.
- Token counts are estimates (~4 characters per token), not a real tokenizer.
- The in-memory index suits corpora up to roughly tens of thousands of
  chunks. It is a lab bench, not a search server: no persistence, no
  incremental indexing, no access control.
- Stopwords are English-only; tokenisation itself is Unicode-aware.
- Metrics are only as good as your labelled set. Fifteen questions can rank
  configurations; they cannot certify production quality.

## Layout

```
src/rq6.js        core: chunking, indexing, ranking, evaluation, reports
src/cli.js        command line interface
src/server.js     local web studio server (127.0.0.1)
src/mcp.js        MCP stdio server (6 tools)
public/index.html studio page
examples/         demo corpus (10 docs) and labelled eval set (15 queries)
test/             node:test suite (24 tests)
SKILL.md          notes for AI agents using this repo
```

## Licence

MIT — see `LICENSE`.

Inspired by [jamwithai/production-agentic-rag-course](https://github.com/jamwithai/production-agentic-rag-course)
and its week-by-week production RAG build; RQ-6 is an original, offline
measurement tool for the retrieval layer such systems depend on.
