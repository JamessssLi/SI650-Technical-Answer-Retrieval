#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

const { values } = parseArgs({ options: {
  forum: { type: 'string', default: 'unix' },
  query: { type: 'string' },
  qid: { type: 'string' },
  top: { type: 'string', default: '5' },
  list: { type: 'boolean' },
  help: { type: 'boolean' },
} });

if (values.help) {
  console.log('node search.mjs [--forum unix|android] (--query "title" | --qid ID | --list) [--top 1-10]');
  process.exit(0);
}

const fail = message => {
  console.error(message);
  process.exit(2);
};

const hosts = { unix: 'unix.stackexchange.com', android: 'android.stackexchange.com' };
const forum = values.forum;
if (!Object.hasOwn(hosts, forum)) fail('Choose --forum unix or --forum android.');
if ([values.query !== undefined, values.qid !== undefined, Boolean(values.list)].filter(Boolean).length !== 1) {
  fail('Choose one of --query, --qid, or --list. Use --help for options.');
}
const top = Number(values.top);
if (!Number.isInteger(top) || top < 1 || top > 10) fail('--top must be an integer from 1 to 10.');

const { queries, answers } = JSON.parse(readFileSync(new URL(`demo/${forum}.json`, import.meta.url), 'utf8'));
const normalize = s => s.trim().toLowerCase().replace(/\s+/g, ' ');
if (values.list) {
  for (const [qid, { title }] of Object.entries(queries)) console.log(`${qid}\t${title}`);
  process.exit(0);
}

let qid = values.qid;
if (values.query !== undefined) {
  const input = normalize(values.query);
  if (!input) fail('Enter a nonempty title or title fragment.');
  const titles = Object.entries(queries);
  const exact = titles.filter(([, entry]) => normalize(entry.title) === input);
  const matches = exact.length ? exact : titles.filter(([, entry]) => normalize(entry.title).includes(input));
  if (matches.length === 0) fail('No matching cached query. Use --list or search by title fragment.');
  if (matches.length > 1) {
    fail('Multiple cached queries match. Use --qid with one of these IDs:\n' +
      matches.slice(0, 12).map(([id, { title }]) => `${id}\t${title}`).join('\n'));
  }
  qid = matches[0][0];
}
if (!Object.hasOwn(queries, qid)) fail('That query ID is absent from the cached test set. Use --list.');
const { title, user, ranked } = queries[qid];
const host = hosts[forum];
const author = id => id && id !== '-1' ? `Stack Exchange user ${id} (https://${host}/users/${id})` : 'Stack Exchange contributor';
console.log(`${title} [${forum} Q${qid}]\nhttps://${host}/questions/${qid}\n${author(user)}`);
console.log('\nDevelopment-selected HyDE/BM25 + BGE-small, frozen ranking:\n');
for (const [index, [aid, score]] of ranked.slice(0, top).entries()) {
  const answer = answers[aid];
  console.log(`${index + 1}. ${answer.title}  [${score.toFixed(6)}]\n   https://${host}/a/${aid}\n   ${author(answer.user)}`);
}
