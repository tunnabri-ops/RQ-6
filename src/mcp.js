#!/usr/bin/env node
'use strict';
/**
 * Minimal MCP stdio server (JSON-RPC over newline-delimited JSON).
 * Lets an AI agent chunk, search, evaluate and sweep a corpus the user
 * supplies in the tool call. Nothing leaves the machine.
 */
const readline = require('node:readline');
const rq6 = require('./rq6');

const corpusProp = {
  type: 'array',
  description: 'Documents: [{ id, title?, text }]',
  items: {
    type: 'object',
    properties: {
      id: { type: 'string' },
      title: { type: 'string' },
      text: { type: 'string' },
    },
    required: ['id', 'text'],
  },
};
const evalProp = {
  type: 'array',
  description: 'Labelled queries: [{ query, relevant: ["doc-id"] or { "doc-id": grade } }]',
  items: { type: 'object' },
};
const configProps = {
  strategy: { type: 'string', enum: ['sentence', 'paragraph', 'heading', 'fixed'] },
  size: { type: 'number' },
  overlap: { type: 'number' },
  method: { type: 'string', enum: ['bm25', 'tfidf', 'hybrid'] },
  alpha: { type: 'number' },
  k: { type: 'number' },
  mmr: { type: 'number' },
  dedupeDoc: { type: 'boolean' },
};

const TOOLS = [
  {
    name: 'rq6_search',
    description: 'Chunk and search a corpus with BM25, TF-IDF, or a hybrid blend.',
    inputSchema: {
      type: 'object',
      properties: { documents: corpusProp, query: { type: 'string' }, ...configProps },
      required: ['documents', 'query'],
    },
    run: (a) => rq6.search(
      rq6.buildIndex(rq6.chunkCorpus(a.documents, a)), a.query, a,
    ),
  },
  {
    name: 'rq6_answer',
    description: 'Extractive cited answer: only sentences that exist in the corpus.',
    inputSchema: {
      type: 'object',
      properties: { documents: corpusProp, query: { type: 'string' }, sentences: { type: 'number' }, ...configProps },
      required: ['documents', 'query'],
    },
    run: (a) => rq6.extractiveAnswer(a.documents, a.query, a),
  },
  {
    name: 'rq6_evaluate',
    description: 'Recall@k, precision@k, MRR, nDCG@k and hit rate for one configuration, with failing queries.',
    inputSchema: {
      type: 'object',
      properties: { documents: corpusProp, evalSet: evalProp, ...configProps },
      required: ['documents', 'evalSet'],
    },
    run: (a) => {
      const { perQuery, ...summary } = rq6.evaluate(a.documents, a.evalSet, a);
      return summary;
    },
  },
  {
    name: 'rq6_sweep',
    description: 'Try the default chunking/ranking configurations against an eval set and rank them.',
    inputSchema: {
      type: 'object',
      properties: { documents: corpusProp, evalSet: evalProp },
      required: ['documents', 'evalSet'],
    },
    run: (a) => rq6.sweep(a.documents, a.evalSet),
  },
  {
    name: 'rq6_chunk',
    description: 'Show how a configuration chunks a corpus (ids, headings, sizes).',
    inputSchema: {
      type: 'object',
      properties: { documents: corpusProp, ...configProps },
      required: ['documents'],
    },
    run: (a) => rq6.chunkCorpus(a.documents, a)
      .map(({ id, heading, chars, words, text }) => ({ id, heading, chars, words, text })),
  },
  {
    name: 'rq6_validate',
    description: 'Check a corpus and eval set for duplicate ids, empty text, unknown references.',
    inputSchema: {
      type: 'object',
      properties: { documents: corpusProp, evalSet: evalProp },
      required: ['documents'],
    },
    run: (a) => rq6.validate(a.documents, a.evalSet || null),
  },
];

function handle(message) {
  const { id, method, params } = message;
  const reply = (result) => ({ jsonrpc: '2.0', id, result });
  const fail = (code, text) => ({ jsonrpc: '2.0', id, error: { code, message: text } });
  try {
    if (method === 'initialize') {
      return reply({
        protocolVersion: '2024-11-05',
        capabilities: { tools: {} },
        serverInfo: { name: 'rq-6', version: '1.0.0' },
      });
    }
    if (method === 'notifications/initialized') return null;
    if (method === 'tools/list') {
      return reply({ tools: TOOLS.map(({ name, description, inputSchema }) => ({ name, description, inputSchema })) });
    }
    if (method === 'tools/call') {
      const tool = TOOLS.find((t) => t.name === params.name);
      if (!tool) return fail(-32602, `unknown tool: ${params.name}`);
      const output = tool.run(params.arguments || {});
      return reply({ content: [{ type: 'text', text: JSON.stringify(output, null, 2) }] });
    }
    if (method === 'ping') return reply({});
    return fail(-32601, `unknown method: ${method}`);
  } catch (error) {
    return fail(-32000, error.message);
  }
}

if (require.main === module) {
  const rl = readline.createInterface({ input: process.stdin });
  rl.on('line', (line) => {
    if (!line.trim()) return;
    let message;
    try {
      message = JSON.parse(line);
    } catch {
      return;
    }
    const response = handle(message);
    if (response && message.id !== undefined) process.stdout.write(`${JSON.stringify(response)}\n`);
  });
}

module.exports = { handle, TOOLS };
