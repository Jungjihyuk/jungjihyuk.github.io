// Obsidian 학습 노트의 제목과 연결만 뽑아 지식 지도 데이터를 만든다. 노트는 읽기만 하고 본문은 담지 않는다.
// 실행: npm run map   (다른 vault: npm run map -- <경로>)
import fs from 'node:fs';
import path from 'node:path';

const vault = process.argv[2] ?? path.join(process.env.HOME, 'Documents/life/MY_BRAIN');
const root = path.join(vault, '2. Study');
const topics = JSON.parse(fs.readFileSync('src/data/topics.json', 'utf8'));
const nfc = (s) => s.normalize('NFC');
// 글 머리에 topic 을 적은 새 글을 주제에 더한다.
for (const f of fs.readdirSync('../content/posts', { recursive: true })) {
  if (!/^(Learn|Build|Use|Career)\/.*index\.md$/.test(f)) continue;
  const head = fs.readFileSync(path.join('../content/posts', f), 'utf8').split(/^---$/m)[1] ?? '', get = (k) => head.match(new RegExp(`^${k}:[ \\t]*(\\S+)`, 'm'))?.[1];
  const t = topics.find((x) => x.id === get('topic'));
  if (!t || !get('slug') || get('draft') === 'true') continue;
  for (const x of topics) x.posts = x.posts.filter((p) => p !== get('slug'));
  t.posts.push(get('slug'));
}

// topics.json 의 dirs 에 적힌 폴더만 읽는다. 아래 이름이 들어간 노트는 뺀다.
const skip = /excalidraw|backup|Before|mindmap|테스트$|대회|세미나|Lantern Harness|Personal Memory|수업 자료|\/errors\/|error 모음|Error 모음|README|대시보드|로드맵/;
// 글과 같은 주제를 다룬 노트. 노트에는 블로그 링크가 없어서 손으로 잇는다.
const same = {
  magic_method: ['Magic method'], stack: ['Stack, Queue, Deque'], queue: ['Stack, Queue, Deque', '동적 배열과 큐'], deque: ['Stack, Queue, Deque'],
  'python-skills': ['Helper Functions'], nlp: ['nlp', 'subword'], deeplearning: ['deeplearning_history'], AILecture_deeplearning: ['deeplearning_performance'],
  AILecture_pandas: ['DtypeWarning'], AILecture_python: ['변수와 메모리', '객체지향'], objectModel: ['Javascript'], search_algorithm: ['DAG'],
};

const files = fs.readdirSync(root, { recursive: true }).map(nfc).filter((f) => f.endsWith('.md') && !/(^|\/)\./.test(f) && !skip.test(f));
const topicOf = (f) => topics.flatMap((t) => t.dirs.map((d) => [t.id, d])).filter(([, d]) => f.startsWith(d + '/')).sort((a, b) => b[1].length - a[1].length)[0]?.[0];
const base = (f) => path.basename(f, '.md');
const clean = (s) => s.replace(/^\d+[-.]\s*/, '').replace(/(?<=[a-z])_(?=[a-z])/gi, ' ').replace(/(?<=\S)-(?=[가-힣])|(?<=[가-힣])-(?=\S)/g, ' ').replace(/\s+/g, ' ').trim();

const notes = new Map(), mocs = new Set();
for (const f of files) {
  const key = base(f).toLowerCase();
  if (/MOC/.test(f)) mocs.add(key);
  else if (topicOf(f) && !notes.has(key)) notes.set(key, { f, topic: topicOf(f) });
}
const edges = new Map();
const add = (a, b) => { if (a !== b) edges.set([a, b].sort().join('\n'), [a, b]); };
for (const f of files) {
  const from = base(f).toLowerCase(), text = nfc(fs.readFileSync(path.join(root, f), 'utf8'));
  const targets = [...text.matchAll(/\[\[([^\]|#]+)/g), ...text.matchAll(/\]\(([^)\s]+?\.md)\)/g)].map((m) => {
    let s = m[1]; try { s = decodeURIComponent(s); } catch {}
    return s.trim().split('/').at(-1).replace(/\.md$/, '').toLowerCase();
  });
  for (const to of targets) {
    if (notes.has(from) && notes.has(to)) add(from, to);
    // MOC 는 주제 등불 하나로 모은다.
    else if (mocs.has(from) && notes.has(to)) add(to, '#' + notes.get(to).topic);
    else if (notes.has(from) && mocs.has(to)) add(from, '#' + notes.get(from).topic);
  }
}
for (const t of topics) for (const p of t.posts) {
  add('@' + p, '#' + t.id);
  for (const n of same[p] ?? []) notes.has(n.toLowerCase()) ? add('@' + p, n.toLowerCase()) : console.warn('없는 노트:', p, n);
}
const linked = new Set([...edges.values()].flat());
const nodes = [
  ...topics.map((t) => ({ key: '#' + t.id, kind: 'topic', name: t.name, topic: t.id })),
  ...topics.flatMap((t) => t.posts.map((p) => ({ key: '@' + p, kind: 'post', name: p, topic: t.id }))),
  ...[...notes].filter(([k]) => linked.has(k)).map(([key, n]) => ({ key, kind: 'note', name: clean(base(n.f)), topic: n.topic })),
];
const at = new Map(nodes.map((n, i) => [n.key, i]));
const links = [...edges.values()].map(([a, b]) => [at.get(a), at.get(b)]);

// 배치. 주제 자리로 당기고, 이어진 것끼리 모으고, 겹치면 민다. 같은 입력이면 늘 같은 모양이 나온다.
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const home = Object.fromEntries(topics.map((t) => [t.id, t.at]));
for (const n of nodes) { const [x, y] = home[n.topic], a = rnd() * 6.283, r = n.kind === 'topic' ? 0 : 30 + rnd() * 90; n.x = x + Math.cos(a) * r; n.y = y + Math.sin(a) * r; }
const size = (n) => (n.kind === 'topic' ? 30 : n.kind === 'post' ? 23 : 13);
for (let s = 0; s < 500; s++) {
  const k = 1 - s / 500, v = nodes.map(() => [0, 0]);
  for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) {
    const a = nodes[i], b = nodes[j]; let dx = a.x - b.x || .1, dy = a.y - b.y || .1; const d = Math.hypot(dx, dy); if (d > 170) continue;
    const min = size(a) + size(b), f = (150 / (d * d) + (d < min ? (min - d) * .45 / d : 0));
    v[i][0] += dx * f; v[i][1] += dy * f; v[j][0] -= dx * f; v[j][1] -= dy * f;
  }
  for (const [i, j] of links) {
    const a = nodes[i], b = nodes[j], dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1, near = a.topic === b.topic, f = (d - 48) / d * (near ? .035 : .0025);
    v[i][0] += dx * f; v[i][1] += dy * f; v[j][0] -= dx * f; v[j][1] -= dy * f;
  }
  nodes.forEach((n, i) => {
    const [hx, hy] = home[n.topic], g = n.kind === 'topic' ? .4 : .028;
    v[i][0] += (hx - n.x) * g; v[i][1] += (hy - n.y) * g;
    const m = Math.hypot(...v[i]), c = Math.min(m, 14 * k + .6) / (m || 1); n.x += v[i][0] * c; n.y += v[i][1] * c;
  });
}
const out = { made: new Date().toISOString().slice(0, 10), nodes: nodes.map((n) => ({ kind: n.kind, name: n.kind === 'post' ? n.key.slice(1) : n.name, topic: n.topic, x: Math.round(n.x), y: Math.round(n.y) })), links };
fs.writeFileSync('src/data/graph.json', JSON.stringify(out));
const cnt = (k) => nodes.filter((n) => n.kind === k).length;
console.log(`주제 ${cnt('topic')} · 글 ${cnt('post')} · 노트 ${cnt('note')} · 연결 ${links.length}`);
console.log(topics.map((t) => `${t.name} ${nodes.filter((n) => n.topic === t.id && n.kind === 'note').length}`).join(' / '));
const xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y); console.log('범위', Math.min(...xs) | 0, Math.max(...xs) | 0, Math.min(...ys) | 0, Math.max(...ys) | 0);
