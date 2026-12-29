import { defineConfig } from 'astro/config';

// 글 페이지 시안. 개발 서버에서만 /drafts/ 로 열리고 빌드에는 들어가지 않는다.
const drafts = {
  name: 'drafts',
  hooks: {
    'astro:config:setup': ({ command, injectRoute }) => {
      if (command !== 'dev') return;
      for (const [pattern, file] of [['/drafts/1', '1'], ['/drafts/2', '2'], ['/drafts/2/map', '2-map'], ['/drafts/3', '3'], ['/drafts/4', '4'], ['/drafts/4/map', '4-map']])
        injectRoute({ pattern, entrypoint: `./drafts/${file}.astro` });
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
