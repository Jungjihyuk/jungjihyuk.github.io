# 점등인의 블로그

Astro로 만든 블로그. 글은 이 폴더가 아니라 `../content/posts` 에 있다.

## 글 쓰기

`content/posts/<Learn|Build|Use>/<분류>/<글 폴더>/index.md` 를 만든다. 커리어 글은 `content/posts/Career/<글 폴더>/index.md` 에 둔다. 사진은 같은 폴더에 두고 `![설명](images/사진.png)` 로 넣는다.

```yaml
---
title: 글 제목
date: 2027-01-05
draft: true
description: 목록에 보일 한 줄
categories: [Agent]
tags: [mcp]
topic: agent
level: 3
writing: human
image: images/cover.png
slug: mcp-tool-calling
---
```

- 글 종류별 틀은 공개하지 않는 개인 노트(Obsidian)에 있다.
- 주소는 `/posts/<slug>/` 가 된다.
- `topic` 은 지식 지도의 주제다. `src/data/topics.json` 의 id 가운데 고른다. 비우면 "기타"로 간다.
- `level` 은 지식 지도에 보일 이해 수준(1~4)이다. 비우면 단계 없이 나온다.
- `writing` 은 글을 쓴 방법이다. 비우면 표시하지 않는다. 영어판이 다르면 `en.md` 에 따로 적는다.
  - `human`: 문장을 모두 직접 썼다. 자료 조사에 AI를 쓴 것은 괜찮다.
  - `assisted`: 문장은 직접 썼고, 오타나 구조, 교정에 AI의 도움을 받았다.
  - `generated`: 문장을 대부분 AI가 썼고, 나는 검토하고 조금 고쳤다.
- `image` 는 글 목록에 보일 대표 이미지다. 글 폴더의 `images/` 에 두고 경로를 적는다. 비우면 기본 그림이 나온다.
- `draft: true` 인 글은 개발 서버에서만 보인다. 올릴 때 `false` 로 바꾼다.

## 자주 고치는 곳

| 바꿀 것 | 파일 |
| --- | --- |
| 앱 소개, 앞으로 쓸 글, 걸어온 길의 사건 | `src/data/site.ts` |
| 지식 지도의 주제 이름, 소개, 읽을 노트 폴더 | `src/data/topics.json` |
| 지식 지도의 이해 수준 | Obsidian 노트의 속성이나 글 머리의 `level: 1`~`4`. 단계 이름과 색은 `src/data/levels.ts` |
| 글의 영어판 | 글과 같은 폴더에 `en.md`, `Archive` 의 글은 `<이름>.en.md` (`title`, `description`, `draft`). 있으면 글에 KO/EN 버튼이 생긴다 |
| 소개 페이지 | 한국어 `../content/about/index.md`, 영어 `../content/about/en.md` |
| 색, 머리말, 꼬리말 | `src/layouts/Base.astro` |
| 첫 화면 / 글 목록 / 글 / 앱 | `src/pages/index.astro` / `posts/index.astro` / `[...path].astro` / `apps.astro` |

건드리지 않을 파일: `src/data/old-paths.json`. 옛 글 36편의 주소를 지킨다.
`src/live/git.md` 는 Git 글을 다시 쓰는 동안 보여 줄 현재 공개본이다. 새 글을 올린 뒤 지운다.

## 명령

```bash
npm run dev      # 미리 보기 (http://localhost:4321)
npm run build    # dist/ 에 완성본 만들기
npm run map      # Obsidian 노트에서 지식 지도 다시 만들기 (노트는 읽기만 하고, 제목, 연결, 이해 수준만 담는다)
                 # 있던 노트는 제자리에 둔다. 배치를 처음부터 다시 하려면 npm run map -- --fresh
```

## 배포

`master` 에 올리면 `.github/workflows/deploy.yml` 이 사이트를 만들어 올린다. 방문자 수를 새로 읽으려고 매일 낮에도 한 번 돈다.
저장소의 Settings → Pages → Source 가 **GitHub Actions** 여야 한다.

## 방문 통계

- 측정 ID 는 `src/data/site.ts` 의 `ga` 다.
- 내 방문 빼기: 배포된 블로그의 `/my-visits/` 를 PC 와 휴대폰에서 한 번씩 열어 누른다.
- 꼬리말의 방문자 수는 `scripts/visitors.mjs` 가 GA4 에서 읽는다. 저장소의 Settings → Secrets and variables → Actions 에 두 값이 있어야 보인다.
  - Variables `GA_PROPERTY`: GA4 속성 ID (숫자. `G-` 로 시작하는 측정 ID 가 아니다)
  - Secrets `GA_KEY`: GA4 속성에 뷰어로 넣은 서비스 계정의 열쇠 JSON
- 숫자가 안 보이면 GitHub 의 Actions 탭에서 마지막 실행의 경고를 본다. 저장소가 60일 동안 조용하면 매일 도는 실행이 멈추니 거기서 다시 켠다.
