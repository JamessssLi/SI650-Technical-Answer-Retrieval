import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';

const dataUrl = new URL('results/evidence.json.gz', import.meta.url);
const { forums, comparisons, audit, auditSize, weights, diagnostics } =
  JSON.parse(gunzipSync(readFileSync(dataUrl)));
const metrics = ['nDCG@10', 'Recall@100', 'MRR@10', 'Success@1'];
const mean = values => values.reduce((sum, n) => sum + n, 0) / values.length;
const near = (a, b) => Math.abs(a - b) <= 1e-10;
const percent = value => (100 * value).toFixed(1) + '%';

function scores(ideal, hits) {
  const idealDcg = ideal.slice(0, 10).reduce((sum, grade, i) => sum + grade / Math.log2(i + 2), 0);
  let dcg = 0;
  for (let i = 0; i < hits.length && hits[i] <= 10; i += 2) {
    dcg += hits[i + 1] / Math.log2(hits[i] + 1);
  }
  return [dcg / idealDcg, hits.length / 2 / ideal.length, hits[0] <= 10 ? 1 / hits[0] : 0, Number(hits[0] === 1)];
}
function ensure(ok, message) {
  if (!ok) throw Error(message);
}

const published = readFileSync(new URL('results/FULL_METRICS.md', import.meta.url), 'utf8');
const columns = {};
let forum = '';
for (const line of published.split('\n')) {
  if (line.startsWith('## ')) forum = line.slice(3).toLowerCase();
  if (!line.startsWith('| ') || !forum) continue;
  const [, system, ...values] = line.split('|').map(s => s.trim());
  if (values.length >= 4 && values[0] !== '' && Number.isFinite(Number(values[0]))) {
    columns[forum + '/' + system] = values.slice(0, 4).map(Number);
  }
}

const perQuery = {};
const means = {};
let runCount = 0;
for (const [site, { qids, ideal, runs }] of Object.entries(forums)) {
  ensure(qids.length === (site === 'unix' ? 981 : 1010), 'Query count mismatch');
  ensure(Object.keys(runs).length === 77, 'System count mismatch');
  perQuery[site] = {};
  console.log('\n' + site.toUpperCase() + ': ' + qids.length + ' queries');
  console.log('System                                    ' + metrics.map(m => m.padStart(12)).join(''));
  for (const [system, rows] of Object.entries(runs)) {
    ensure(rows.length === qids.length, 'Incomplete ranking evidence');
    const values = rows.map((hits, i) => scores(ideal[i], hits));
    const summary = metrics.map((_, m) => mean(values.map(row => row[m])));
    const key = site + '/' + system;
    const expected = columns[key];
    ensure(expected && summary.every((m, i) => Math.abs(m - expected[i]) <= 0.00000051), 'Metric mismatch: ' + key);
    perQuery[site][system] = values;
    means[key] = summary;
    runCount++;
    if (['S1_bm25_DR-A', 'S4_hyde_bge-small__w03'].includes(system)) {
      console.log(system.padEnd(42) + summary.map(m => m.toFixed(6).padStart(12)).join(''));
    }
  }
}

const groups = new Map();
for (const row of comparisons) {
  const key = [row.forum, row.cohort, row.family].join('/');
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push(row);
}
for (const [key, rows] of groups) {
  const { forum, cohort } = rows[0];
  const keep = new Set(forums[forum].cohorts[cohort]);
  const indices = forums[forum].qids.flatMap((q, i) => keep.has(q) ? [i] : []);
  const sorted = rows.slice().sort((a, b) => a.p_ttest - b.p_ttest);
  let holm = 0;
  sorted.forEach((row, i) => {
    const before = perQuery[forum][row.baseline];
    const after = perQuery[forum][row.candidate];
    const delta = mean(indices.map(k => after[k][0] - before[k][0]));
    holm = Math.min(1, Math.max(holm, row.p_ttest * (sorted.length - i)));
    ensure(indices.length === row.n && near(delta, row.delta) && near(holm, row.p_holm), 'Comparison mismatch: ' + key + '/' + row.id);
    ensure((delta > 0 && row.ci95[0] > 0 && holm < 0.05) === row.positive, 'Positive decision mismatch');
    ensure((delta < 0 && row.ci95[1] < 0 && holm < 0.05) === row.negative, 'Negative decision mismatch');
  });
}
console.log('\nVerified ' + runCount + ' ranking summaries and ' + comparisons.length + ' comparisons.');
console.log('Comparison decisions use the archived paired-test p-values and bootstrap intervals.');

console.log('\nManual audit: ' + auditSize.queries + ' queries, ' + auditSize.uniqueItems + ' distinct items');
const unixIndices = new Map(forums.unix.qids.map((q, i) => [q, i]));
for (const [system, { rows, expected }] of Object.entries(audit)) {
  const reviewed = rows.reduce((sum, row) => sum + row.reviewed, 0);
  const useful = rows.reduce((sum, row) => sum + row.useful, 0);
  ensure(reviewed === expected.rate.judged_occurrences && useful === expected.rate.newly_relevant, 'Audit count mismatch');
  const before = rows.map(row => perQuery.unix[system][unixIndices.get(row.q)]);
  const after = rows.map(row => scores(row.ideal, row.hits));
  metrics.forEach((metric, i) => {
    const original = mean(before.map(row => row[i]));
    const pooled = mean(after.map(row => row[i]));
    const full = means['unix/' + system][i] + (pooled - original) * rows.length / forums.unix.qids.length;
    ensure(near(original, expected.sensitivity.sample_original[metric]) &&
           near(pooled, expected.sensitivity.sample_pooled_human_labels[metric]) &&
           near(full, expected.sensitivity.full_test_partially_augmented[metric]), 'Audit sensitivity mismatch');
  });
  console.log(system + ': ' + useful + '/' + reviewed + ' useful (' + percent(useful / reviewed) + ')');
}

const best = weights.reduce((a, b) => a[1] >= b[1] ? a : b);
console.log('\nBest tested BM25 weight on Unix development: ' + best[0].toFixed(1) + ' (nDCG@10 ' + best[1].toFixed(4) + ')');
for (const [system, rate] of diagnostics) {
  console.log('Unix BGE depth-20 ' + system.split('::')[2] + ': ' +
    percent(rate) + ' truncated; nDCG@10 ' + means['unix/' + system][0].toFixed(4));
}
