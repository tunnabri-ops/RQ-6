'use strict';
/**
 * RQ-6 — retrieval quality lab.
 *
 * Everything here is offline and deterministic: chunk a corpus several ways,
 * index it with BM25 and TF-IDF, search it (keyword, vector-style cosine, or
 * a hybrid of both with optional MMR diversification), and measure the
 * result against a labelled evaluation set before you wire any of it to a
 * model. No embeddings, no API keys, no network.
 */

const STOPWORDS = new Set((
  'a an the and or but if then else when while of at by for with about into ' +
  'through after over between out against during without before under around ' +
  'among is are was were be been being have has had do does did will would ' +
  'shall should can could may might must i you he she it we they this that ' +
  'these those as to in on from not no yes so than too very'
).split(' '));

function tokenize(text, options = {}) {
  const useStopwords = options.stopwords !== false;
  const tokens = String(text == null ? '' : text)
    .toLowerCase()
    .match(/[\p{L}\p{M}\p{N}]+/gu) || [];
  return tokens.filter((t) => t.length > 1 && (!useStopwords || !STOPWORDS.has(t)));
}

function splitSentences(text) {
  const matches = String(text || '').match(/[^.!?\n]+[.!?]+["')\]]*\s*|[^.!?\n]+$/g) || [];
  return matches.map((s) => s.trim()).filter(Boolean);
}

function estimateTokens(text) {
  return Math.ceil(String(text || '').length / 4);
}

function escapeHtml(value) {
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function checkChunkOptions(options) {
  const size = options.size == null ? 600 : Number(options.size);
  const overlap = options.overlap == null ? 80 : Number(options.overlap);
  if (!Number.isFinite(size) || size < 20) throw new Error('chunk size must be at least 20 characters');
  if (!Number.isFinite(overlap) || overlap < 0 || overlap >= size) {
    throw new Error('overlap must be >= 0 and smaller than chunk size');
  }
  return { size, overlap };
}

/** Pack text units (sentences/paragraphs) into chunks of at most `size` chars. */
function packUnits(units, size, overlap) {
  const chunks = [];
  let current = [];
  let length = 0;
  const flush = () => {
    if (!current.length) return;
    chunks.push(current.join(' '));
    // Carry trailing units totalling up to `overlap` chars into the next chunk.
    const carry = [];
    let carried = 0;
    for (let i = current.length - 1; i >= 0 && carried < overlap; i -= 1) {
      carry.unshift(current[i]);
      carried += current[i].length + 1;
    }
    current = overlap > 0 ? carry : [];
    length = current.reduce((sum, u) => sum + u.length + 1, 0);
  };
  for (const unit of units) {
    if (unit.length > size) {
      // A single oversized unit falls back to fixed windows.
      if (current.length) { chunks.push(current.join(' ')); current = []; length = 0; }
      for (let start = 0; start < unit.length; start += size - overlap) {
        chunks.push(unit.slice(start, start + size));
        if (start + size >= unit.length) break;
      }
      continue;
    }
    if (length + unit.length + 1 > size && current.length) flush();
    // After a flush the carried overlap plus this unit can still exceed size
    // when overlap is large; drop carry rather than emit an oversized chunk.
    while (current.length && length + unit.length + 1 > size) {
      length -= current[0].length + 1;
      current.shift();
    }
    current.push(unit);
    length += unit.length + 1;
  }
  if (current.length) {
    const tail = current.join(' ');
    // Avoid a final chunk that is pure overlap of the previous one.
    if (!chunks.length || !chunks[chunks.length - 1].endsWith(tail)) chunks.push(tail);
  }
  return chunks;
}

function headingSections(text) {
  const sections = [];
  let heading = null;
  let lines = [];
  const flush = () => {
    const body = lines.join('\n').trim();
    if (body || heading) sections.push({ heading, body });
    lines = [];
  };
  for (const line of String(text).split('\n')) {
    const match = line.match(/^(#{1,6})\s+(.+)$/);
    if (match) {
      flush();
      heading = match[2].trim();
    } else {
      lines.push(line);
    }
  }
  flush();
  return sections.filter((s) => s.body);
}

/**
 * Chunk one document. Strategies: 'sentence' (default), 'paragraph',
 * 'heading' (markdown sections, heading kept on each chunk), 'fixed'
 * (character windows). Returns chunks with stable ids `<docId>#<n>`.
 */
function chunkDocument(doc, options = {}) {
  if (!doc || !doc.id) throw new Error('document needs an id');
  const text = String(doc.text == null ? '' : doc.text).trim();
  if (!text) return [];
  const strategy = options.strategy || 'sentence';
  const { size, overlap } = checkChunkOptions(options);
  let pieces = []; // { text, heading }
  if (strategy === 'fixed') {
    for (let start = 0; start < text.length; start += size - overlap) {
      pieces.push({ text: text.slice(start, start + size).trim(), heading: null });
      if (start + size >= text.length) break;
    }
  } else if (strategy === 'paragraph') {
    const paragraphs = text.split(/\n\s*\n/).map((p) => p.replace(/\s+/g, ' ').trim()).filter(Boolean);
    pieces = packUnits(paragraphs, size, overlap).map((t) => ({ text: t, heading: null }));
  } else if (strategy === 'heading') {
    for (const section of headingSections(text)) {
      const units = splitSentences(section.body.replace(/\s+/g, ' '));
      for (const t of packUnits(units.length ? units : [section.body], size, overlap)) {
        pieces.push({ text: t, heading: section.heading });
      }
    }
  } else if (strategy === 'sentence') {
    const units = splitSentences(text.replace(/\s+/g, ' '));
    pieces = packUnits(units.length ? units : [text], size, overlap)
      .map((t) => ({ text: t, heading: null }));
  } else {
    throw new Error(`unknown chunk strategy: ${strategy}`);
  }
  return pieces.filter((p) => p.text).map((piece, index) => ({
    id: `${doc.id}#${index}`,
    docId: doc.id,
    title: doc.title || doc.id,
    index,
    heading: piece.heading,
    text: piece.text,
    chars: piece.text.length,
    words: piece.text.split(/\s+/).filter(Boolean).length,
  }));
}

function chunkCorpus(docs, options = {}) {
  if (!Array.isArray(docs)) throw new Error('corpus must be an array of documents');
  return docs.flatMap((doc) => chunkDocument(doc, options));
}

/** Build BM25 + TF-IDF statistics over chunks. */
function buildIndex(chunks) {
  if (!Array.isArray(chunks) || !chunks.length) throw new Error('cannot index an empty chunk list');
  const df = new Map();
  const entries = chunks.map((chunk) => {
    const tokens = tokenize(`${chunk.heading || ''} ${chunk.text}`);
    const tf = new Map();
    for (const token of tokens) tf.set(token, (tf.get(token) || 0) + 1);
    for (const token of tf.keys()) df.set(token, (df.get(token) || 0) + 1);
    return { chunk, tokens, tf, tokenSet: new Set(tokens), length: tokens.length };
  });
  const n = entries.length;
  const avgLength = entries.reduce((sum, e) => sum + e.length, 0) / n || 1;
  const bm25Idf = new Map();
  const tfidfIdf = new Map();
  for (const [term, freq] of df) {
    bm25Idf.set(term, Math.log(1 + (n - freq + 0.5) / (freq + 0.5)));
    tfidfIdf.set(term, Math.log((n + 1) / (freq + 1)) + 1);
  }
  for (const entry of entries) {
    entry.vector = new Map();
    let norm = 0;
    for (const [term, count] of entry.tf) {
      const weight = (1 + Math.log(count)) * tfidfIdf.get(term);
      entry.vector.set(term, weight);
      norm += weight * weight;
    }
    entry.norm = Math.sqrt(norm) || 1;
  }
  return { entries, df, bm25Idf, tfidfIdf, avgLength, size: n };
}

function jaccard(a, b) {
  if (!a.size || !b.size) return 0;
  let shared = 0;
  for (const item of a) if (b.has(item)) shared += 1;
  return shared / (a.size + b.size - shared);
}

/**
 * Search an index. method: 'bm25' | 'tfidf' | 'hybrid' (alpha weights BM25).
 * mmr < 1 diversifies with Maximal Marginal Relevance; dedupeDoc keeps only
 * the best chunk per document.
 */
function search(index, query, options = {}) {
  const k = Math.max(1, Math.min(100, Number(options.k) || 5));
  const method = options.method || 'hybrid';
  if (!['bm25', 'tfidf', 'hybrid'].includes(method)) throw new Error(`unknown search method: ${method}`);
  const alpha = options.alpha == null ? 0.6 : Math.min(1, Math.max(0, Number(options.alpha)));
  const mmr = options.mmr == null ? 1 : Math.min(1, Math.max(0, Number(options.mmr)));
  const queryTokens = tokenize(query);
  const uniqueQuery = [...new Set(queryTokens)];
  if (!uniqueQuery.length) return [];

  const queryTf = new Map();
  for (const token of queryTokens) queryTf.set(token, (queryTf.get(token) || 0) + 1);
  const queryVector = new Map();
  let queryNorm = 0;
  for (const [term, count] of queryTf) {
    const weight = (1 + Math.log(count)) * (index.tfidfIdf.get(term) || Math.log(index.size + 1) + 1);
    queryVector.set(term, weight);
    queryNorm += weight * weight;
  }
  queryNorm = Math.sqrt(queryNorm) || 1;

  const k1 = 1.5;
  const b = 0.75;
  const scored = [];
  for (const entry of index.entries) {
    let bm25 = 0;
    let dot = 0;
    const matched = [];
    for (const term of uniqueQuery) {
      const tf = entry.tf.get(term);
      if (!tf) continue;
      matched.push(term);
      bm25 += index.bm25Idf.get(term)
        * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * entry.length) / index.avgLength)));
      dot += queryVector.get(term) * entry.vector.get(term);
    }
    if (!matched.length) continue;
    scored.push({ entry, bm25, tfidf: dot / (queryNorm * entry.norm), matched });
  }
  if (!scored.length) return [];

  const maxBm25 = Math.max(...scored.map((s) => s.bm25)) || 1;
  const maxTfidf = Math.max(...scored.map((s) => s.tfidf)) || 1;
  for (const s of scored) {
    s.score = method === 'bm25' ? s.bm25 / maxBm25
      : method === 'tfidf' ? s.tfidf / maxTfidf
        : alpha * (s.bm25 / maxBm25) + (1 - alpha) * (s.tfidf / maxTfidf);
  }
  scored.sort((x, y) => y.score - x.score || x.entry.chunk.id.localeCompare(y.entry.chunk.id));

  let pool = scored;
  if (options.dedupeDoc) {
    const seen = new Set();
    pool = pool.filter((s) => {
      if (seen.has(s.entry.chunk.docId)) return false;
      seen.add(s.entry.chunk.docId);
      return true;
    });
  }

  let picked;
  if (mmr >= 1) {
    picked = pool.slice(0, k);
  } else {
    picked = [];
    const rest = pool.slice(0, Math.max(k * 5, k));
    while (picked.length < k && rest.length) {
      let best = 0;
      let bestValue = -Infinity;
      rest.forEach((candidate, i) => {
        const redundancy = picked.length
          ? Math.max(...picked.map((p) => jaccard(candidate.entry.tokenSet, p.entry.tokenSet)))
          : 0;
        const value = mmr * candidate.score - (1 - mmr) * redundancy;
        if (value > bestValue) { bestValue = value; best = i; }
      });
      picked.push(rest.splice(best, 1)[0]);
    }
  }

  return picked.map((s, rank) => ({
    rank: rank + 1,
    chunkId: s.entry.chunk.id,
    docId: s.entry.chunk.docId,
    title: s.entry.chunk.title,
    heading: s.entry.chunk.heading,
    score: Number(s.score.toFixed(6)),
    bm25: Number(s.bm25.toFixed(6)),
    tfidf: Number(s.tfidf.toFixed(6)),
    matchedTerms: s.matched,
    text: s.entry.chunk.text,
  }));
}

function normaliseRelevant(relevant) {
  // Accepts ['doc-a', ...] or { 'doc-a': 2, 'doc-b#1': 1 } (graded).
  if (Array.isArray(relevant)) return new Map(relevant.map((id) => [String(id), 1]));
  if (relevant && typeof relevant === 'object') {
    return new Map(Object.entries(relevant).map(([id, grade]) => [id, Number(grade) || 0]));
  }
  return new Map();
}

function gradeOf(result, relevantMap) {
  if (relevantMap.has(result.chunkId)) return relevantMap.get(result.chunkId);
  if (relevantMap.has(result.docId)) return relevantMap.get(result.docId);
  return 0;
}

/** Structural checks over a corpus + evaluation set. Returns { ok, issues }. */
function validate(docs, evalSet) {
  const issues = [];
  if (!Array.isArray(docs) || !docs.length) issues.push('corpus is empty');
  const ids = new Set();
  for (const doc of docs || []) {
    if (!doc || !doc.id) { issues.push('a document is missing its id'); continue; }
    if (ids.has(doc.id)) issues.push(`duplicate document id: ${doc.id}`);
    ids.add(doc.id);
    if (!String(doc.text || '').trim()) issues.push(`document ${doc.id} has empty text`);
  }
  if (evalSet != null) {
    if (!Array.isArray(evalSet) || !evalSet.length) issues.push('evaluation set is empty');
    (evalSet || []).forEach((item, i) => {
      if (!item || !String(item.query || '').trim()) issues.push(`eval item ${i} has an empty query`);
      const relevant = normaliseRelevant(item && item.relevant);
      if (!relevant.size) issues.push(`eval item ${i} (${(item && item.query) || '?'}) lists no relevant documents`);
      for (const [id, grade] of relevant) {
        const docId = id.split('#')[0];
        if (!ids.has(docId)) issues.push(`eval item ${i} references unknown document: ${id}`);
        if (!(grade > 0)) issues.push(`eval item ${i} gives ${id} a non-positive grade`);
      }
    });
  }
  return { ok: issues.length === 0, issues };
}

const DEFAULT_CONFIG = {
  strategy: 'sentence', size: 600, overlap: 80,
  method: 'hybrid', alpha: 0.6, k: 5, mmr: 1, dedupeDoc: false,
};

/**
 * Run a labelled evaluation set through one configuration.
 * Metrics: recall@k, precision@k, MRR, nDCG@k, hit rate — plus the queries
 * that missed, so you can see exactly what to fix.
 */
function evaluate(docs, evalSet, config = {}) {
  const cfg = { ...DEFAULT_CONFIG, ...config };
  const check = validate(docs, evalSet);
  const fatal = check.issues.filter((i) => !i.includes('unknown document'));
  if (fatal.length) throw new Error(`invalid input: ${fatal.join('; ')}`);
  const started = Date.now();
  const chunks = chunkCorpus(docs, cfg);
  const index = buildIndex(chunks);
  const buildMs = Date.now() - started;

  const perQuery = evalSet.map((item) => {
    const relevant = normaliseRelevant(item.relevant);
    const results = search(index, item.query, cfg);
    const matchedKeys = new Set();
    let hits = 0;
    let firstRelevantRank = 0;
    let dcg = 0;
    results.forEach((result, i) => {
      const grade = gradeOf(result, relevant);
      if (grade > 0) {
        const key = relevant.has(result.chunkId) ? result.chunkId : result.docId;
        // Only the first chunk of a relevant document earns gain, otherwise
        // small chunks from one document push nDCG above 1.
        if (!matchedKeys.has(key)) {
          matchedKeys.add(key);
          hits += 1;
          dcg += (2 ** grade - 1) / Math.log2(i + 2);
        }
        if (!firstRelevantRank) firstRelevantRank = i + 1;
      }
    });
    const ideal = [...relevant.values()].sort((x, y) => y - x).slice(0, cfg.k);
    const idcg = ideal.reduce((sum, grade, i) => sum + (2 ** grade - 1) / Math.log2(i + 2), 0);
    const missed = [...relevant.keys()].filter((id) => !matchedKeys.has(id));
    return {
      query: item.query,
      retrieved: results.map((r) => r.chunkId),
      hits,
      recall: relevant.size ? hits / relevant.size : 0,
      precision: hits / cfg.k,
      reciprocalRank: firstRelevantRank ? 1 / firstRelevantRank : 0,
      ndcg: idcg ? dcg / idcg : 0,
      hit: hits > 0,
      missed,
    };
  });

  const mean = (pick) => perQuery.reduce((sum, q) => sum + pick(q), 0) / perQuery.length;
  const metrics = {
    recall: mean((q) => q.recall),
    precision: mean((q) => q.precision),
    mrr: mean((q) => q.reciprocalRank),
    ndcg: mean((q) => q.ndcg),
    hitRate: mean((q) => (q.hit ? 1 : 0)),
  };
  for (const key of Object.keys(metrics)) metrics[key] = Number(metrics[key].toFixed(6));

  return {
    config: cfg,
    documents: docs.length,
    chunks: chunks.length,
    avgChunkChars: Math.round(chunks.reduce((s, c) => s + c.chars, 0) / chunks.length),
    buildMs,
    queries: perQuery.length,
    metrics,
    failures: perQuery.filter((q) => q.recall < 1),
    perQuery,
    warnings: check.issues,
  };
}

function defaultSweepConfigs() {
  const configs = [];
  for (const strategy of ['sentence', 'paragraph', 'heading', 'fixed']) {
    for (const size of [300, 600, 1000]) {
      configs.push({
        name: `${strategy}-${size}`,
        strategy, size, overlap: Math.round(size * 0.15),
        method: 'hybrid', alpha: 0.6, k: 5,
      });
    }
  }
  configs.push(
    { name: 'sentence-600-bm25', strategy: 'sentence', size: 600, overlap: 90, method: 'bm25', k: 5 },
    { name: 'sentence-600-tfidf', strategy: 'sentence', size: 600, overlap: 90, method: 'tfidf', k: 5 },
    { name: 'sentence-600-mmr', strategy: 'sentence', size: 600, overlap: 90, method: 'hybrid', alpha: 0.6, k: 5, mmr: 0.7 },
    { name: 'sentence-600-dedupe', strategy: 'sentence', size: 600, overlap: 90, method: 'hybrid', alpha: 0.6, k: 5, dedupeDoc: true },
  );
  return configs;
}

/** Try many configurations against the same eval set and rank them. */
function sweep(docs, evalSet, configs) {
  const list = Array.isArray(configs) && configs.length ? configs : defaultSweepConfigs();
  const rows = list.map((config, i) => {
    const result = evaluate(docs, evalSet, config);
    return {
      name: config.name || `config-${i + 1}`,
      config: result.config,
      chunks: result.chunks,
      avgChunkChars: result.avgChunkChars,
      buildMs: result.buildMs,
      metrics: result.metrics,
      failures: result.failures.length,
    };
  });
  rows.sort((a, b) =>
    b.metrics.ndcg - a.metrics.ndcg
    || b.metrics.recall - a.metrics.recall
    || b.metrics.mrr - a.metrics.mrr
    || a.chunks - b.chunks);
  rows.forEach((row, i) => { row.rank = i + 1; });
  return { best: rows[0] || null, rows };
}

/**
 * Assemble retrieved chunks into a cited context block that fits a token
 * budget (estimated at ~4 chars/token). Chunks that do not fit are skipped,
 * not truncated mid-sentence.
 */
function contextPack(results, options = {}) {
  const budget = Math.max(50, Number(options.budgetTokens) || 1200);
  const included = [];
  const skipped = [];
  let used = 0;
  for (const result of results || []) {
    const block = `[${included.length + 1}] (${result.chunkId}${result.heading ? ` · ${result.heading}` : ''}) ${result.text}`;
    const cost = estimateTokens(block);
    if (used + cost > budget && included.length) {
      skipped.push(result.chunkId);
      continue;
    }
    included.push({ citation: included.length + 1, chunkId: result.chunkId, docId: result.docId, tokens: cost, block });
    used += cost;
  }
  return {
    budgetTokens: budget,
    usedTokens: used,
    included: included.map(({ citation, chunkId, docId, tokens }) => ({ citation, chunkId, docId, tokens })),
    skipped,
    text: included.map((i) => i.block).join('\n\n'),
  };
}

/**
 * Extractive answer: the sentences from the top chunks that actually mention
 * the query terms, each with its citation. No model, no invented text — if
 * nothing matches, it says so.
 */
function extractiveAnswer(docs, query, options = {}) {
  const cfg = { ...DEFAULT_CONFIG, ...options };
  const chunks = chunkCorpus(docs, cfg);
  const index = buildIndex(chunks);
  const results = search(index, query, { ...cfg, k: Math.max(cfg.k, 5) });
  const queryTerms = new Set(tokenize(query));
  const candidates = [];
  const seen = new Set();
  for (const result of results) {
    for (const sentence of splitSentences(result.text)) {
      const key = sentence.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      const terms = new Set(tokenize(sentence));
      const overlap = [...queryTerms].filter((t) => terms.has(t)).length;
      if (!overlap) continue;
      candidates.push({
        sentence,
        chunkId: result.chunkId,
        docId: result.docId,
        score: overlap / Math.max(1, queryTerms.size) + result.score / 10,
      });
    }
  }
  candidates.sort((a, b) => b.score - a.score);
  const picked = candidates.slice(0, Math.max(1, Number(options.sentences) || 3));
  return {
    query,
    grounded: picked.length > 0,
    answer: picked.length
      ? picked.map((p, i) => `${p.sentence} [${i + 1}]`).join(' ')
      : 'No passage in the corpus mentions those terms.',
    citations: picked.map((p, i) => ({ citation: i + 1, chunkId: p.chunkId, docId: p.docId, sentence: p.sentence })),
    retrieved: results.map((r) => r.chunkId),
  };
}

/** Parse an eval CSV: header `query,relevant`, relevant ids separated by `;`. */
function parseEvalCsv(text) {
  const rows = [];
  let row = [];
  let field = '';
  let quoted = false;
  const source = String(text || '');
  for (let i = 0; i < source.length; i += 1) {
    const ch = source[i];
    if (quoted) {
      if (ch === '"' && source[i + 1] === '"') { field += '"'; i += 1; }
      else if (ch === '"') quoted = false;
      else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') { row.push(field); field = ''; }
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && source[i + 1] === '\n') i += 1;
      row.push(field); field = '';
      if (row.some((c) => c.trim())) rows.push(row);
      row = [];
    } else field += ch;
  }
  row.push(field);
  if (row.some((c) => c.trim())) rows.push(row);
  if (!rows.length) return [];
  const header = rows[0].map((h) => h.trim().toLowerCase());
  const qi = header.indexOf('query');
  const ri = header.indexOf('relevant');
  if (qi < 0 || ri < 0) throw new Error('eval CSV needs query,relevant columns');
  return rows.slice(1).map((cells) => ({
    query: (cells[qi] || '').trim(),
    relevant: (cells[ri] || '').split(';').map((s) => s.trim()).filter(Boolean),
  })).filter((item) => item.query);
}

function pct(value) { return `${(value * 100).toFixed(1)}%`; }

function reportMarkdown(sweepResult, title = 'Retrieval evaluation') {
  const lines = [
    `# ${title}`,
    '',
    '| Rank | Configuration | Chunks | Recall@k | Precision@k | MRR | nDCG@k | Hit rate | Failing queries |',
    '|---:|---|---:|---:|---:|---:|---:|---:|---:|',
  ];
  for (const row of sweepResult.rows) {
    const m = row.metrics;
    lines.push(`| ${row.rank} | ${row.name} | ${row.chunks} | ${pct(m.recall)} | ${pct(m.precision)} | ${m.mrr.toFixed(3)} | ${m.ndcg.toFixed(3)} | ${pct(m.hitRate)} | ${row.failures} |`);
  }
  if (sweepResult.best) {
    lines.push('', `Best configuration: **${sweepResult.best.name}** `
      + `(nDCG@k ${sweepResult.best.metrics.ndcg.toFixed(3)}, recall@k ${pct(sweepResult.best.metrics.recall)}).`);
  }
  lines.push('', 'Measured offline with BM25/TF-IDF retrieval. '
    + 'These numbers compare configurations on your labelled set; they do not predict '
    + 'embedding-model quality or answer quality.');
  return lines.join('\n');
}

function reportHtml(sweepResult, title = 'Retrieval evaluation') {
  const rows = sweepResult.rows.map((row) => {
    const m = row.metrics;
    return `<tr><td>${row.rank}</td><td>${escapeHtml(row.name)}</td><td>${row.chunks}</td>`
      + `<td>${pct(m.recall)}</td><td>${pct(m.precision)}</td><td>${m.mrr.toFixed(3)}</td>`
      + `<td>${m.ndcg.toFixed(3)}</td><td>${pct(m.hitRate)}</td><td>${row.failures}</td></tr>`;
  }).join('\n');
  return '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
    + `<title>${escapeHtml(title)}</title>`
    + '<style>body{font-family:system-ui,sans-serif;margin:2rem;color:#17202a}'
    + 'table{border-collapse:collapse}th,td{border:1px solid #ccd;padding:.4rem .6rem;text-align:right}'
    + 'th{background:#f2f4f7}td:nth-child(2){text-align:left}</style></head><body>'
    + `<h1>${escapeHtml(title)}</h1><table><thead><tr><th>Rank</th><th>Configuration</th>`
    + '<th>Chunks</th><th>Recall@k</th><th>Precision@k</th><th>MRR</th><th>nDCG@k</th>'
    + `<th>Hit rate</th><th>Failing queries</th></tr></thead><tbody>${rows}</tbody></table>`
    + '<p>Measured offline with BM25/TF-IDF retrieval; compares configurations on your '
    + 'labelled set only.</p></body></html>';
}

module.exports = {
  tokenize,
  splitSentences,
  estimateTokens,
  escapeHtml,
  chunkDocument,
  chunkCorpus,
  buildIndex,
  search,
  validate,
  evaluate,
  sweep,
  defaultSweepConfigs,
  contextPack,
  extractiveAnswer,
  parseEvalCsv,
  reportMarkdown,
  reportHtml,
  DEFAULT_CONFIG,
};
