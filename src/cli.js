#!/usr/bin/env node
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const rq6 = require('./rq6');

const EXAMPLES = path.join(__dirname, '..', 'examples');

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function loadCorpus(file) {
  const data = readJson(file);
  return Array.isArray(data) ? data : data.documents || data.corpus;
}

function loadEval(file) {
  if (file.endsWith('.csv')) return rq6.parseEvalCsv(fs.readFileSync(file, 'utf8'));
  const data = readJson(file);
  return Array.isArray(data) ? data : data.eval || data.queries;
}

function parseArgs(argv) {
  const args = { _: [] };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg.startsWith('--')) {
      const [key, inline] = arg.slice(2).split('=');
      args[key] = inline !== undefined ? inline : argv[++i];
    } else args._.push(arg);
  }
  return args;
}

function configFrom(args) {
  const config = {};
  if (args.strategy) config.strategy = args.strategy;
  if (args.size) config.size = Number(args.size);
  if (args.overlap) config.overlap = Number(args.overlap);
  if (args.method) config.method = args.method;
  if (args.alpha) config.alpha = Number(args.alpha);
  if (args.k) config.k = Number(args.k);
  if (args.mmr) config.mmr = Number(args.mmr);
  if (args.dedupe) config.dedupeDoc = true;
  return config;
}

function print(value) {
  process.stdout.write(`${typeof value === 'string' ? value : JSON.stringify(value, null, 2)}\n`);
}

const HELP = `RQ-6 — retrieval quality lab (offline, zero dependencies)

Usage:
  rq6 demo                              Evaluate + sweep the bundled example corpus
  rq6 search <corpus.json> "<query>"    Search a corpus
  rq6 answer <corpus.json> "<query>"    Extractive, cited answer from the corpus
  rq6 context <corpus.json> "<query>"   Cited context pack within a token budget
  rq6 eval <corpus.json> <eval.json|eval.csv>
  rq6 sweep <corpus.json> <eval.json> [--format md|html|json]
  rq6 chunk <corpus.json>               Show the chunks a configuration produces
  rq6 validate <corpus.json> [eval.json]
  rq6 serve [--port 4173]               Local web studio on 127.0.0.1

Options:
  --strategy sentence|paragraph|heading|fixed   (default sentence)
  --size N --overlap N                          chunk size/overlap in characters
  --method bm25|tfidf|hybrid --alpha 0..1       ranking (alpha weights BM25)
  --k N --mmr 0..1 --dedupe                     result count, diversification
  --budget N                                    context-pack token budget
`;

function main(argv) {
  const args = parseArgs(argv);
  const [command, first, second] = args._;
  const config = configFrom(args);

  switch (command) {
    case undefined:
    case 'help':
    case '--help':
      print(HELP);
      return;
    case 'demo': {
      const docs = loadCorpus(path.join(EXAMPLES, 'corpus.json'));
      const evalSet = loadEval(path.join(EXAMPLES, 'eval.json'));
      print(rq6.reportMarkdown(rq6.sweep(docs, evalSet), 'RQ-6 demo sweep'));
      return;
    }
    case 'search': {
      const docs = loadCorpus(first);
      const chunks = rq6.chunkCorpus(docs, config);
      print(rq6.search(rq6.buildIndex(chunks), second, config));
      return;
    }
    case 'answer':
      print(rq6.extractiveAnswer(loadCorpus(first), second, config));
      return;
    case 'context': {
      const docs = loadCorpus(first);
      const chunks = rq6.chunkCorpus(docs, config);
      const results = rq6.search(rq6.buildIndex(chunks), second, { ...config, k: config.k || 10 });
      print(rq6.contextPack(results, { budgetTokens: Number(args.budget) || 1200 }));
      return;
    }
    case 'eval': {
      const result = rq6.evaluate(loadCorpus(first), loadEval(second), config);
      const { perQuery, ...summary } = result;
      print(args.full ? result : summary);
      return;
    }
    case 'sweep': {
      const result = rq6.sweep(loadCorpus(first), loadEval(second));
      if (args.format === 'html') print(rq6.reportHtml(result));
      else if (args.format === 'json') print(result);
      else print(rq6.reportMarkdown(result));
      return;
    }
    case 'chunk':
      print(rq6.chunkCorpus(loadCorpus(first), config)
        .map(({ id, heading, chars, words }) => ({ id, heading, chars, words })));
      return;
    case 'validate':
      print(rq6.validate(loadCorpus(first), second ? loadEval(second) : null));
      return;
    case 'serve': {
      const { startServer } = require('./server');
      const port = Number(args.port) || 4173;
      startServer(port).then(() => {
        process.stdout.write(`RQ-6 studio at http://127.0.0.1:${port}\n`);
      });
      return;
    }
    default:
      process.stderr.write(`unknown command: ${command}\n\n${HELP}`);
      process.exitCode = 1;
  }
}

if (require.main === module) {
  try {
    main(process.argv.slice(2));
  } catch (error) {
    process.stderr.write(`rq6: ${error.message}\n`);
    process.exitCode = 1;
  }
}

module.exports = { main, parseArgs, loadCorpus, loadEval };
