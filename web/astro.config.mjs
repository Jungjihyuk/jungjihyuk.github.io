import fs from 'node:fs';
import { defineConfig } from 'astro/config';

// 화면 시안. 이 컴퓨터의 drafts/ 에 있을 때만, 개발 서버에서만 열린다. look-1.astro 는 /drafts/look/1/ 이 된다.
const dir = new URL('./drafts/', import.meta.url);
const drafts = {
  name: 'drafts',
  hooks: {
    'astro:config:setup': ({ command, injectRoute }) => {
      if (command !== 'dev' || !fs.existsSync(dir)) return;
      for (const f of fs.readdirSync(dir).filter((f) => /^[a-z0-9-]+\.astro$/.test(f)))
        injectRoute({ pattern: `/drafts/${f.slice(0, -6).replace('-', '/')}`, entrypoint: `./drafts/${f}` });
    },
  },
};

export default defineConfig({
  integrations: [drafts],
  site: 'https://jungjihyuk.github.io',
  devToolbar: { enabled: false },
  // 글은 한 단계 위 content/posts 에서 그대로 읽는다.
  vite: { server: { fs: { allow: ['..'] } } },
  markdown: {
    shikiConfig: {
      themes: { light: 'github-light', dark: 'github-dark' },
      defaultColor: false,
    },
  },
  // 옛 블로그의 목록 주소는 글 목록으로 보낸다.
  redirects: {
    '/categories': '/posts/',
    '/tags': '/posts/',
    '/page': '/posts/',
    '/page/archives': '/posts/',
    '/page/search': '/posts/',
  },
});
