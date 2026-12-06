/* Dependency-free DOM/interaction smoke; does not claim browser layout verification. */
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const root = path.resolve(__dirname, '..');
const template = fs.readFileSync(path.join(root, 'docs/current/demo/template.html'), 'utf8');
const html = fs.readFileSync(path.join(root, 'docs/current/demo/index.html'), 'utf8');
const payload = JSON.parse(fs.readFileSync(path.join(root, 'docs/current/demo/replay.json'), 'utf8'));
const extensions = JSON.parse(fs.readFileSync(path.join(root, 'docs/current/demo/extensions.json'), 'utf8'));
const extraEmbedded = html.match(/const EXTRA = ([\s\S]*?);\nconst by/)[1];
assert.deepEqual(JSON.parse(extraEmbedded), extensions);
assert.deepEqual(extensions.main_counts, {higher:22,lower:20,not_rejected:20,not_testable:1});
assert.equal(extensions.practical_wins,20);
assert.equal(extensions.policy_contrasts.length,16);
const embedded = html.match(/const DATA = ([\s\S]*?);\nlet timer/)[1];
assert.deepEqual(JSON.parse(embedded), payload, 'Cached data must match replay.json');
assert.ok(html.replace(embedded, '/*REPLAY_DATA*/ null').replace(extraEmbedded, '/*EXTENSIONS_DATA*/ null') === template, 'Cached template differs');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = {};
for (const id of ['case', 'policy', 'step', 'prev', 'next', 'play', 'info', 'content', 'extensions', 'study-summary']) {
  elements[id] = { selectedIndex: 0, value: '0', max: 0, disabled: false, innerHTML: '',
    setAttribute(name, value) { this[name] = value; } };
}
let callback = null;
const context = vm.createContext({
  document: { getElementById: id => elements[id], querySelectorAll: () => Object.values(elements) },
  setInterval: fn => { callback = fn; return 1; },
  clearInterval: () => { callback = null; },
});
vm.runInContext(script, context);
let traces = 0;
for (let c = 0; c < payload.cases.length; c++) {
  elements.case.selectedIndex = c;
  elements.case.onchange();
  for (let p = 0; p < payload.cases[c].policies.length; p++) {
    elements.policy.selectedIndex = p;
    elements.policy.onchange();
    assert.equal(elements.prev.disabled, true);
    assert.match(elements.content.innerHTML, /CI 95% chưa hiệu chỉnh/);
    elements.play.onclick();
    assert.equal(typeof callback, 'function');
    callback();
    elements.policy.onchange();
    assert.equal(callback, null, 'Changing policy must stop playback');
    elements.step.value = String(Number(elements.step.max));
    elements.step.oninput();
    assert.equal(elements.next.disabled, true);
    elements.play.onclick();
    assert.equal(Number(elements.step.value), 0, 'Play at end restarts');
    elements.case.onchange();
    assert.equal(callback, null, 'Changing case must stop playback');
    traces++;
  }
}
assert.match(html, /Test đã được xem/);
assert.match(html, /MaskablePPO/);
assert.match(elements.extensions.innerHTML, /Kết quả mở rộng/);
assert.match(elements.extensions.innerHTML, /Nairobi/);
assert.match(elements.extensions.innerHTML, /R1\/T600/);
assert.match(elements['study-summary'].innerHTML, /22 cao hơn/);
console.log(JSON.stringify({ cases: payload.cases.length, traces_checked: traces, cached_template_match: true,
  controls_passed: true, browser_visual_review: false }, null, 2));
