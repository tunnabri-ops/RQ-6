'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const rq6 = require('../src/rq6');
const { handle } = require('../src/mcp');
const { createServer } = require('../src/server');

const docs = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'examples', 'corpus.json'), 'utf8'));
const evalSet = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'examples', 'eval.json'), 'utf8'));

test('tokenize lowercases, keeps unicode words, drops stopwords', () => {
  assert.deepEqual(rq6.tokenize('The Quick, brown-fox!'), ['quick', 'brown', 'fox']);
  assert.deepEqual(rq6.tokenize('ঢাকা শহর'), ['ঢাকা', 'শহর']);
  assert.deepEqual(rq6.tokenize('the and of', { stopwords: false }), ['the', 'and', 'of']);
});

test('sentence chunking respects size and keeps stable ids', () => {
  const chunks = rq6.chunkDocument(docs[0], { strategy: 'sentence', size: 200, overlap: 40 });
  assert.ok(chunks.length > 1);
  assert.equal(chunks[0].id, 'chunking#0');
  for (const chunk of chunks) assert.ok(chunk.chars <= 200, `${chunk.id} is ${chunk.chars} chars`);
});

test('overlap repeats trailing sentences in the next chunk', () => {
  const doc = { id: 'd', text: 'Alpha one here. Bravo two here. Charlie three here. Delta four here.' };
  const chunks = rq6.chunkDocument(doc, { strategy: 'sentence', size: 40, overlap: 20 });
  assert.ok(chunks.length >= 2);
  const shared = rq6.splitSentences(chunks[0].text)
    .some((s) => chunks[1].text.includes(s));
  assert.ok(shared, 'expected an overlapped sentence');
});

test('heading chunking keeps the section heading on each chunk', () => {
  const chunks = rq6.chunkDocument(docs[0], { strategy: 'heading', size: 300, overlap: 0 });
  const headings = new Set(chunks.map((c) => c.heading));
  assert.ok(headings.has('Chunking'));
  assert.ok(headings.has('Choosing a size'));
});

test('fixed chunking windows the raw text', () => {
  const chunks = rq6.chunkDocument({ id: 'x', text: 'a'.repeat(250) },
    { strategy: 'fixed', size: 100, overlap: 25 });
  assert.equal(chunks.length, 3);
  assert.equal(chunks[0].chars, 100);
});

test('paragraph chunking packs whole paragraphs', () => {
  const doc = { id: 'p', text: 'First paragraph stays whole.\n\nSecond paragraph also whole.' };
  const chunks = rq6.chunkDocument(doc, { strategy: 'paragraph', size: 500, overlap: 0 });
  assert.equal(chunks.length, 1);
  assert.match(chunks[0].text, /First paragraph/);
  assert.match(chunks[0].text, /Second paragraph/);
});

test('chunk options are validated', () => {
  assert.throws(() => rq6.chunkDocument(docs[0], { size: 10 }), /at least 20/);
  assert.throws(() => rq6.chunkDocument(docs[0], { size: 100, overlap: 100 }), /overlap/);
  assert.throws(() => rq6.chunkDocument(docs[0], { strategy: 'nope' }), /unknown chunk strategy/);
});

test('BM25 ranks the exact-term document first', () => {
  const chunks = rq6.chunkCorpus(docs, {});
  const results = rq6.search(rq6.buildIndex(chunks), 'BM25 rare terms length normalisation', { method: 'bm25' });
  assert.equal(results[0].docId, 'bm25');
  assert.ok(results[0].matchedTerms.includes('bm25'));
});

test('hybrid and tfidf search both find the hybrid document', () => {
  const index = rq6.buildIndex(rq6.chunkCorpus(docs, {}));
  for (const method of ['hybrid', 'tfidf']) {
    const results = rq6.search(index, 'keyword vector similarity synonyms identifiers', { method });
    assert.equal(results[0].docId, 'hybrid', method);
  }
});

test('search returns nothing for stopword-only or unmatched queries', () => {
  const index = rq6.buildIndex(rq6.chunkCorpus(docs, {}));
  assert.deepEqual(rq6.search(index, 'the and of'), []);
  assert.deepEqual(rq6.search(index, 'quantum chromodynamics lattice'), []);
});

test('dedupeDoc keeps one chunk per document', () => {
  const index = rq6.buildIndex(rq6.chunkCorpus(docs, { size: 200, overlap: 30 }));
  const results = rq6.search(index, 'chunk chunks size overlap', { k: 8, dedupeDoc: true });
  const ids = results.map((r) => r.docId);
  assert.equal(new Set(ids).size, ids.length);
});

test('MMR diversification still returns k distinct chunks', () => {
  const index = rq6.buildIndex(rq6.chunkCorpus(docs, { size: 200, overlap: 60 }));
  const results = rq6.search(index, 'retrieval chunks documents evaluation', { k: 4, mmr: 0.5 });
  assert.equal(results.length, 4);
  assert.equal(new Set(results.map((r) => r.chunkId)).size, 4);
});

test('evaluate computes perfect scores on a trivially separable set', () => {
  const corpus = [
    { id: 'cats', text: 'Cats sleep all day and chase mice at night.' },
    { id: 'dogs', text: 'Dogs bark at strangers and fetch sticks in parks.' },
  ];
  const result = rq6.evaluate(corpus, [{ query: 'cats chase mice', relevant: ['cats'] }], { k: 1 });
  assert.equal(result.metrics.recall, 1);
  assert.equal(result.metrics.precision, 1);
  assert.equal(result.metrics.mrr, 1);
  assert.equal(result.metrics.ndcg, 1);
  assert.equal(result.failures.length, 0);
});

test('evaluate reports missed relevant documents as failures', () => {
  const result = rq6.evaluate(docs, [
    { query: 'BM25 rare terms', relevant: ['bm25', 'caching'] },
  ], { k: 2 });
  assert.equal(result.failures.length, 1);
  assert.deepEqual(result.failures[0].missed, ['caching']);
  assert.equal(result.metrics.recall, 0.5);
});

test('graded relevance feeds nDCG', () => {
  const result = rq6.evaluate(docs, evalSet, {});
  assert.ok(result.metrics.ndcg > 0.7, `nDCG ${result.metrics.ndcg}`);
  assert.ok(result.metrics.recall > 0.7, `recall ${result.metrics.recall}`);
  assert.equal(result.queries, evalSet.length);
});

test('validate catches duplicates, empty text and unknown references', () => {
  const check = rq6.validate(
    [{ id: 'a', text: 'hello world' }, { id: 'a', text: '' }],
    [{ query: 'hello', relevant: ['ghost'] }],
  );
  assert.equal(check.ok, false);
  assert.ok(check.issues.some((i) => i.includes('duplicate')));
  assert.ok(check.issues.some((i) => i.includes('empty text')));
  assert.ok(check.issues.some((i) => i.includes('unknown document')));
  assert.equal(rq6.validate(docs, evalSet).ok, true);
});

test('sweep ranks configurations and names a best one', () => {
  const result = rq6.sweep(docs, evalSet);
  assert.equal(result.rows.length, 16);
  assert.equal(result.best.rank, 1);
  for (let i = 1; i < result.rows.length; i += 1) {
    assert.ok(result.rows[i - 1].metrics.ndcg >= result.rows[i].metrics.ndcg);
  }
});

test('context pack respects the token budget and cites chunks', () => {
  const index = rq6.buildIndex(rq6.chunkCorpus(docs, {}));
  const results = rq6.search(index, 'retrieval evaluation chunks', { k: 6 });
  const pack = rq6.contextPack(results, { budgetTokens: 200 });
  assert.ok(pack.usedTokens <= 200 + 60, `used ${pack.usedTokens}`);
  assert.ok(pack.included.length >= 1);
  assert.match(pack.text, /\[1\] \(/);
});

test('extractive answer only quotes corpus sentences, with citations', () => {
  const answer = rq6.extractiveAnswer(docs, 'why does BM25 weight rare terms');
  assert.equal(answer.grounded, true);
  assert.ok(answer.citations.length >= 1);
  assert.equal(answer.citations[0].docId, 'bm25');
  for (const citation of answer.citations) {
    const source = docs.find((d) => d.id === citation.docId).text.replace(/\s+/g, ' ');
    assert.ok(source.includes(citation.sentence), 'sentence must exist verbatim in the corpus');
  }
});

test('extractive answer admits when nothing matches', () => {
  const answer = rq6.extractiveAnswer(docs, 'photosynthesis chlorophyll sunlight');
  assert.equal(answer.grounded, false);
  assert.deepEqual(answer.citations, []);
});

test('parseEvalCsv handles quoted queries and semicolon relevance', () => {
  const parsed = rq6.parseEvalCsv('query,relevant\n"cats, dogs",cats;dogs\nplain,chunking\n');
  assert.deepEqual(parsed, [
    { query: 'cats, dogs', relevant: ['cats', 'dogs'] },
    { query: 'plain', relevant: ['chunking'] },
  ]);
  assert.throws(() => rq6.parseEvalCsv('a,b\n1,2'), /query,relevant/);
});

test('reports render as markdown and escaped HTML', () => {
  const result = rq6.sweep(docs, evalSet, [
    { name: '<script>alert(1)</script>', strategy: 'sentence', size: 600, overlap: 80 },
  ]);
  assert.match(rq6.reportMarkdown(result), /\| Rank \| Configuration \|/);
  const html = rq6.reportHtml(result);
  assert.ok(!html.includes('<script>alert(1)</script>'));
  assert.ok(html.includes('&lt;script&gt;'));
});

test('MCP handler lists tools and runs a search', () => {
  const list = handle({ jsonrpc: '2.0', id: 1, method: 'tools/list' });
  assert.equal(list.result.tools.length, 6);
  const call = handle({
    jsonrpc: '2.0', id: 2, method: 'tools/call',
    params: { name: 'rq6_search', arguments: { documents: docs, query: 'cache index version' } },
  });
  const results = JSON.parse(call.result.content[0].text);
  assert.equal(results[0].docId, 'caching');
});

test('HTTP studio serves the page and the sweep API', async () => {
  const server = createServer();
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    const page = await fetch(`${base}/`);
    assert.equal(page.status, 200);
    assert.match(await page.text(), /RQ-6/);

    const sweepRes = await fetch(`${base}/api/sweep`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: '{}',
    });
    const sweep = await sweepRes.json();
    assert.equal(sweep.rows.length, 16);
    assert.ok(sweep.best.metrics.ndcg > 0);

    const bad = await fetch(`${base}/api/search`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ documents: [], query: 'x' }),
    });
    assert.equal(bad.status, 400);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});
