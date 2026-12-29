import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

// 글 틀의 빈칸(`topic:` 처럼 값이 없는 줄)도 받는다.
const text = z.string().nullish().transform((v) => v ?? '');
const list = z.array(z.string()).nullish().transform((v) => v ?? []);

const schema = z.object({
  title: z.string(),
  date: z.coerce.date(),
  description: text,
  draft: z.boolean().default(false),
  categories: list,
  tags: list,
  image: text, // 대표 이미지. 예: images/cover.png
  topic: text, // 지식 지도의 주제. src/data/topics.json 의 id
});

export const collections = {
  // 목록에 보이는 글: content/posts/{Learn,Build,Use,Career}/**/<폴더>/index.md
  posts: defineCollection({ loader: glob({ base: '../content/posts', pattern: '{Learn,Build,Use,Career}/**/index.md' }), schema }),
  // 글의 영어판: 한국어 글과 같은 폴더의 en.md, Archive 는 <이름>.en.md. 날짜, 태그, 주소는 한국어 글을 따른다.
  english: defineCollection({ loader: glob({ base: '../content/posts', pattern: ['{Learn,Build,Use,Career}/**/en.md', 'Archive/*.en.md'], generateId: ({ entry }) => entry }), schema: z.object({ title: z.string(), description: text, draft: z.boolean().default(false) }) }),
  // 목록에서 뺀 옛 글. 주소로 들어오면 읽을 수 있다.
  archive: defineCollection({ loader: glob({ base: '../content/posts/Archive', pattern: ['*.md', '!*.en.md'] }), schema }),
  // 다시 쓰는 중인 글의 현재 공개본. 새 글의 draft 가 false 가 되면 쓰이지 않는다.
  live: defineCollection({ loader: glob({ base: './src/live', pattern: '*.md' }), schema }),
  about: defineCollection({ loader: glob({ base: '../content/about', pattern: '{index,en}.md' }), schema: z.object({ title: z.string() }) }),
};
