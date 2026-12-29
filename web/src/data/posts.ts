import { getCollection } from 'astro:content';
import oldPaths from './old-paths.json';

const pad = (n: number) => String(n).padStart(2, '0');

// 옛 글은 원래 주소를 지키고, 새 글은 /posts/<slug>/ 를 쓴다.
const pathOf = (id: string) => (oldPaths as Record<string, string>)[id] ?? `posts/${id}`;

const toPost = (e: any, state: 'listed' | 'archive' | 'draft') => {
  const d: Date = e.data.date;
  const path = pathOf(e.id);
  return {
    id: e.id as string, entry: e, state, path, url: encodeURI(`/${path}/`),
    title: e.data.title.trim() as string,
    desc: e.data.description.replace(/<br>/g, '').replace(/'/g, '').trim() as string,
    date: d, year: d.getUTCFullYear(),
    md: `${pad(d.getUTCMonth() + 1)}.${pad(d.getUTCDate())}`,
    full: `${d.getUTCFullYear()}.${pad(d.getUTCMonth() + 1)}.${pad(d.getUTCDate())}`,
    cat: (e.data.categories.at(-1) ?? 'Learn') as string, tags: e.data.tags as string[],
    min: Math.max(1, Math.round((e.body?.length ?? 0) / 900)),
  };
};
export type Post = ReturnType<typeof toPost>;

/** 목록에 보이는 글. 초안은 개발 서버에서만 보이고, 공개본이 따로 있으면 배포 때 그것을 쓴다. */
export async function getPosts(): Promise<Post[]> {
  const live = await getCollection('live');
  const posts = (await getCollection('posts')).flatMap((e) => {
    if (!e.data.draft) return [toPost(e, 'listed')];
    if (import.meta.env.DEV) return [toPost(e, 'draft')];
    const old = live.find((l) => l.id === e.id);
    // 공개본은 옛 카테고리를 쓰므로 새 글의 것을 따른다.
    return old ? [{ ...toPost(old, 'listed'), cat: e.data.categories.at(-1) ?? 'Learn' }] : [];
  });
  return posts.sort((a, b) => +b.date - +a.date);
}

export const getArchive = async () => (await getCollection('archive')).map((e) => toPost(e, 'archive'));

export const byYear = (posts: Post[]) =>
  [...new Set(posts.map((p) => p.year))].map((year) => ({ year, posts: posts.filter((p) => p.year === year) }));
