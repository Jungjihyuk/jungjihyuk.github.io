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
export type Post = ReturnType<typeof toPost> & { en?: English };

type English = { entry: any; title: string; desc: string; draft: boolean; path: string; url: string };
/** 같은 폴더의 en.md, Archive 는 <이름>.en.md. 초안인 영어판은 개발 서버에서만 보인다. */
const englishOf = (e: any, path: string, all: any[]): English | undefined => {
  const entry = all.find((x) => x.filePath === e.filePath?.replace(/(index)?\.md$/, (_: string, index?: string) => (index ? 'en.md' : '.en.md')));
  if (!entry || (entry.data.draft && !import.meta.env.DEV)) return;
  return { entry, title: entry.data.title.trim(), desc: entry.data.description.trim(), draft: entry.data.draft, path: `${path}/en`, url: encodeURI(`/${path}/en/`) };
};

/** 목록에 보이는 글. 초안은 개발 서버에서만 보이고, 공개본이 따로 있으면 배포 때 그것을 쓴다. */
export async function getPosts(): Promise<Post[]> {
  const live = await getCollection('live'), english = await getCollection('english');
  const posts = (await getCollection('posts')).flatMap((e): Post[] => {
    if (!e.data.draft || import.meta.env.DEV) {
      const p = toPost(e, e.data.draft ? 'draft' : 'listed');
      return [{ ...p, en: englishOf(e, p.path, english) }];
    }
    const old = live.find((l) => l.id === e.id);
    // 공개본은 옛 카테고리를 쓰므로 새 글의 것을 따른다.
    return old ? [{ ...toPost(old, 'listed'), cat: e.data.categories.at(-1) ?? 'Learn' }] : [];
  });
  return posts.sort((a, b) => +b.date - +a.date);
}

export const getArchive = async (): Promise<Post[]> => {
  const english = await getCollection('english');
  return (await getCollection('archive')).map((e) => {
    const p = toPost(e, 'archive');
    return { ...p, en: englishOf(e, p.path, english) };
  });
};

export const byYear = (posts: Post[]) =>
  [...new Set(posts.map((p) => p.year))].map((year) => ({ year, posts: posts.filter((p) => p.year === year) }));
