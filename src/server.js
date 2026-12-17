'use strict';
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const rq6 = require('./rq6');

const ROOT = path.join(__dirname, '..');
const MAX_BODY = 2 * 1024 * 1024;

function sendJson(res, status, value) {
  const body = JSON.stringify(value);
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8' });
  res.end(body);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const parts = [];
    let size = 0;
    req.on('data', (part) => {
      size += part.length;
      if (size > MAX_BODY) {
        reject(new Error('request body too large'));
        req.destroy();
        return;
      }
      parts.push(part);
    });
    req.on('end', () => {
      try {
        resolve(parts.length ? JSON.parse(Buffer.concat(parts).toString('utf8')) : {});
      } catch {
        reject(new Error('request body must be JSON'));
      }
    });
    req.on('error', reject);
  });
}

function demoData() {
  return {
    documents: JSON.parse(fs.readFileSync(path.join(ROOT, 'examples', 'corpus.json'), 'utf8')),
    evalSet: JSON.parse(fs.readFileSync(path.join(ROOT, 'examples', 'eval.json'), 'utf8')),
  };
}

function createServer() {
  return http.createServer(async (req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    try {
      if (req.method === 'GET' && url.pathname === '/') {
        const html = fs.readFileSync(path.join(ROOT, 'public', 'index.html'), 'utf8');
        res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        res.end(html);
        return;
      }
      if (req.method === 'GET' && url.pathname === '/api/demo') {
        sendJson(res, 200, demoData());
        return;
      }
      if (req.method === 'POST' && url.pathname.startsWith('/api/')) {
        const body = await readBody(req);
        const documents = body.documents || demoData().documents;
        const evalSet = body.evalSet || demoData().evalSet;
        if (url.pathname === '/api/search') {
          const chunks = rq6.chunkCorpus(documents, body);
          sendJson(res, 200, { results: rq6.search(rq6.buildIndex(chunks), body.query || '', body) });
        } else if (url.pathname === '/api/answer') {
          sendJson(res, 200, rq6.extractiveAnswer(documents, body.query || '', body));
        } else if (url.pathname === '/api/evaluate') {
          const { perQuery, ...summary } = rq6.evaluate(documents, evalSet, body);
          sendJson(res, 200, summary);
        } else if (url.pathname === '/api/sweep') {
          sendJson(res, 200, rq6.sweep(documents, evalSet));
        } else {
          sendJson(res, 404, { error: 'unknown endpoint' });
        }
        return;
      }
      sendJson(res, 404, { error: 'not found' });
    } catch (error) {
      sendJson(res, 400, { error: error.message });
    }
  });
}

function startServer(port = 4173) {
  const server = createServer();
  return new Promise((resolve) => {
    server.listen(port, '127.0.0.1', () => resolve(server));
  });
}

module.exports = { createServer, startServer };
