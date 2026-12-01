/* Precompute the dual walkthrough of docs/project/index.html (Section 5.4), so the page solves nothing in the browser.
 * Runs dual-engine.js (runDual + jointOptimum) on the page's scenario and prints the model as JSON, to paste as
 * MODEL_JSON in the page's walkthrough script.
 *   node docs/project/precompute-dual.js docs/project/dual-engine.js docs/project/index.html out.json
 */
const fs = require('fs');
const E = require(process.argv[2]);
const page = fs.readFileSync(process.argv[3], 'utf8');
const SITES = eval(page.match(/const SITES = (\[[\s\S]*?\]);/)[1]);
const sites = SITES.map(s => Object.assign({}, s)); sites[1].knee = 10;
const inst = { sites, bundles: [{ name: 'Urgent', work: 10 }, { name: 'Flexible', work: 20 }] };
const model = { inst, run: E.runDual(inst, { warmLam: null }), joint: E.jointOptimum(inst), warmLam: null };
let nonfinite = 0;
const json = JSON.stringify(model, (k, v) => {
  if (typeof v === 'number' && !isFinite(v)) { nonfinite++; return v > 0 ? 'Infinity' : v < 0 ? '-Infinity' : 'NaN'; }
  if (typeof v === 'function') throw new Error('function at ' + k);
  return v;
}, 0);
fs.writeFileSync(process.argv[4], json);
console.log('bytes', json.length, 'nonfinite', nonfinite, 'rounds', model.run.rounds.length, 'dual', model.run.final && model.run.final.value, 'joint', model.joint.value);
