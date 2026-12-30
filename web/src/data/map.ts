import { getPosts, type Post } from './posts';
import graph from './graph.json';
import topicList from './topics.json';

export type Node = { kind: string; name: string; topic: string; x: number; y: number; title: string; level?: number; desc?: string; url?: string };

/** 글의 주제. 새 글은 글 머리의 topic, 옛 글은 topics.json 의 posts 를 따른다. */
const topicOf = (p: Post) => {
  const id = p.entry.data.topic || topicList.find((t) => t.posts.includes(p.id))?.id;
  return topicList.some((t) => t.id === id) ? (id as string) : 'etc';
};

export async function getMap() {
  const posts = await getPosts();
  const byId = new Map(posts.map((p) => [p.id, p]));
  const asNode = (p: Post, topic: string, x: number, y: number): Node => ({ kind: 'post', name: p.id, topic, x, y, title: p.title, level: p.entry.data.level ?? undefined, desc: p.desc, url: p.url });

  // 글도 노트도 없는 주제는 첫 글을 올릴 때까지 숨긴다.
  const used = new Set([...posts.map(topicOf), ...graph.nodes.filter((n) => n.kind === 'note').map((n) => n.topic)]);
  // 공개하지 않은 글은 지도에서 뺀다.
  const kept = graph.nodes.map((n, i) => ({ n, i })).filter(({ n }) => (n.kind === 'post' ? byId.has(n.name) : used.has(n.topic)));
  const at = new Map(kept.map(({ i }, k) => [i, k]));
  const nodes: Node[] = kept.map(({ n }) => (n.kind === 'post' ? asNode(byId.get(n.name)!, n.topic, n.x, n.y) : { ...n, title: n.name }));
  const links = (graph.links as [number, number][]).filter(([a, b]) => at.has(a) && at.has(b)).map(([a, b]) => [at.get(a)!, at.get(b)!] as [number, number]);
  const hubOf = (id: string) => nodes.findIndex((n) => n.kind === 'topic' && n.topic === id);

  // 지도를 다시 만들기 전에 쓴 글은 주제 등불 옆 빈자리에 켠다.
  for (const p of posts) {
    const topic = topicOf(p), hub = hubOf(topic);
    if (hub < 0 || nodes.some((n) => n.kind === 'post' && n.name === p.id)) continue;
    let best = [0, 0], room = -1;
    for (let k = 0; k < 48; k++) {
      const r = 60 + (k % 3) * 22, a = (k / 48) * Math.PI * 2, x = nodes[hub].x + Math.cos(a) * r, y = nodes[hub].y + Math.sin(a) * r;
      const d = Math.min(...nodes.map((n) => Math.hypot(n.x - x, n.y - y)));
      if (d > room) { room = d; best = [Math.round(x), Math.round(y)]; }
    }
    nodes.push(asNode(p, topic, best[0], best[1])); links.push([nodes.length - 1, hub]);
  }

  const listOf = (id: string) => posts.filter((p) => topicOf(p) === id);
  const topics = topicList.filter((t) => used.has(t.id)).map((t) => {
    const cross: Record<string, number> = {};
    for (const [a, b] of links) {
      const [x, y] = [nodes[a].topic, nodes[b].topic];
      if (x !== y && (x === t.id || y === t.id)) { const o = x === t.id ? y : x; cross[o] = (cross[o] ?? 0) + 1; }
    }
    // topics.json 에 적은 순서가 먼저, 그다음은 새 글부터.
    const list = listOf(t.id), rank = (p: Post) => { const i = t.posts.indexOf(p.id); return i < 0 ? -1 : i; };
    return {
      id: t.id, name: t.name, line: t.line, list: list.sort((a, b) => rank(a) - rank(b) || +b.date - +a.date),
      notes: nodes.filter((n) => n.kind === 'note' && n.topic === t.id).length,
      next: Object.entries(cross).sort((a, b) => b[1] - a[1]).map(([id]) => ({ id, name: topicList.find((x) => x.id === id)!.name })),
    };
  });
  /** 지도에서 이어진 글. 같은 노트로 이어진 글이 먼저, 그다음은 같은 주제의 글이다. 둘 다 없으면 가장 많이 이어진 주제에서 고른다. */
  const near = (i: number) => links.flatMap(([a, b]) => (a === i ? [b] : b === i ? [a] : []));
  const notesOf = (p: Post) => near(nodes.findIndex((n) => n.kind === 'post' && n.name === p.id)).filter((i) => nodes[i].kind === 'note');
  const related = (p: Post, max = 3) => {
    const topic = topics.find((t) => t.id === topicOf(p));
    if (!topic) return [];
    const mine = notesOf(p), order = topic.list.indexOf(p);
    const score = (q: Post) => notesOf(q).filter((i) => mine.includes(i)).length * 100 + (topicOf(q) === topic.id ? 50 : 0)
      + q.tags.filter((t) => p.tags.includes(t)).length * 5 - (topicOf(q) === topic.id ? Math.abs(topic.list.indexOf(q) - order) / 100 : 0);
    const linked = posts.filter((q) => q !== p && (topicOf(q) === topic.id || notesOf(q).some((i) => mine.includes(i))));
    const pool = linked.length ? linked : (topic.next.map((n) => listOf(n.id)).find((l) => l.length) ?? []);
    return [...pool].sort((a, b) => score(b) - score(a)).slice(0, max);
  };
  const etc = { id: 'etc', name: '기타', line: '아직 주제를 정하지 않은 글이다.', list: listOf('etc'), notes: 0, next: [] };
  return {
    posts, nodes, links, topics, related,
    /** 글이 있는 주제. 글 페이지의 목차에 쓴다. */
    withPosts: [...topics, etc].filter((t) => t.list.length),
    topicOf: (p: Post) => [...topics, etc].find((t) => t.id === topicOf(p))!,
    count: { posts: posts.length, notes: nodes.filter((n) => n.kind === 'note').length },
  };
}
