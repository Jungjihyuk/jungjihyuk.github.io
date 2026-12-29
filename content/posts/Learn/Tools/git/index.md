---
title: Git, 커밋과 포인터로 이해하기
date: 2019-03-12
draft: true
description: Git을 명령어 목록이 아니라 커밋·브랜치·HEAD 세 가지로 다시 정리한 학습 노트.
categories:
  - Tools
tags:
  - git
slug: git
---

Git을 쓸 때 `add`, `commit`, `push`는 바로 따라 하는데 `rebase`, `reset`, `HEAD~2` 같은 건 매번 뭐가 일어나는지 다시 찾아봤다.

결국 Git 저장소의 구조를 한 번 잡고 나서야 대부분의 명령어가 같은 원리로 풀렸다. 이 글은 그 정리다.

## 요약

- Git 저장소에는 **커밋**, **브랜치**, **HEAD** 세 가지가 있다.
- 대부분의 명령어는 이 위에서 셋 중 하나를 한다: 새 커밋 만들기 / 기존 커밋을 복사해 다른 자리에 놓기 / 이름표(브랜치·HEAD) 이동하기.
- 공유된 히스토리는 바꾸지 않는다 — `rebase`, `reset --hard`, force push는 로컬 브랜치 안에서만.

## 저장소에 있는 것

- **커밋**: 한 시점의 작업 스냅샷. 자기 직전 커밋을 부모로 참조한다.
- **브랜치**: 특정 커밋을 가리키는 이름표. `main`, `feature/login` 같은 이름이 이것이다.
- **HEAD**: 지금 내가 서 있는 위치. 보통 브랜치 이름을 가리키고, 가끔 커밋을 직접 가리킨다 (이 경우를 detached HEAD라고 부른다).

커밋들은 부모-자식으로 이어져 있고, 그 위에 브랜치와 HEAD 이름표가 붙어 있다. 예를 들어 `main` 브랜치에서 새 커밋을 만들면:

1. 새 커밋이 생기면서 `main`의 직전 커밋을 부모로 참조한다.
2. `main` 이름표가 새 커밋 쪽으로 이동한다.

그래서 Git에서 "커밋을 지운다"는 엄밀히는 파일을 지우는 게 아니라 **이름표를 이전 커밋으로 되돌리는 것**에 가깝다 (더 이상 닿을 수 없는 커밋이 될 뿐이다).

Git 명령은 대부분 다음 셋 중 하나를 한다.

- 새 커밋을 만든다 — `commit`, `merge`
- 이미 있는 커밋을 복사해 다른 자리에 놓는다 — `rebase`, `cherry-pick`
- 이름표를 다른 커밋으로 옮긴다 — `checkout`, `switch`, `reset`, `branch -f`

앞으로 나오는 명령어를 이 셋 중 어디에 속하는지 매칭해 보면 훨씬 또렷해진다.

## 프로젝트 시작

로컬에서 시작하는 경우.

```bash
git init                          # 현재 폴더 추적 시작
git add <file>                    # 스테이지에 올리기
git commit -m "message"           # 스냅샷 만들기
git remote add origin <url>       # 원격 저장소 연결
git push -u origin main           # 첫 푸시 (upstream 설정)
```

원격에서 클론해 시작하는 경우.

```bash
git clone <url>
# (작업)
git add ..
git commit -m ".."
git push
```

사용자 정보는 한 번만 설정한다.

```bash
git config --global user.name "name"
git config --global user.email "email"
```

## 기본 연산

### commit — 새 커밋 만들기

작업한 내용을 스냅샷으로 고정한다. 커밋은 자기 직전 커밋을 부모로 참조하기 때문에 "이 커밋 이전으로 되돌린다"가 가능해진다.

커밋 단위는 작게, 메시지는 명확하게. 한 가지 변경만 담기고 한 줄 요약이 자연스럽게 나올 때 커밋한다.

```bash
git commit -m "summary"
git commit --amend          # 직전 커밋 내용 정정
```

### branch — 이름표 만들기

브랜치는 커밋을 가리키는 이름표다. 무겁지 않으니 작업 단위로 자잘하게 만들어도 된다.

```bash
git branch bugFix            # 현재 HEAD 위치에 생성
git checkout -b bugFix       # 생성 + 이동을 한 번에
git branch -D bugFix         # 강제 삭제 (커밋 남아있어도)
git push origin :bugFix      # 원격 브랜치 삭제
```

### checkout / switch — HEAD 이동

HEAD를 다른 브랜치나 커밋으로 옮긴다. 옮기면 working tree가 그 시점 파일들로 바뀐다.

```bash
git checkout main
git checkout <커밋해시>       # detached HEAD 상태로 이동
```

최근 Git은 역할을 나눠서 브랜치 이동은 `git switch`, 파일 복원은 `git restore`를 권장한다.

### merge — 두 줄기 합치기

HEAD가 있는 브랜치에 다른 브랜치의 변경을 합친다.

```bash
git checkout main
git merge bugFix
```

충돌 없이 이어지면 fast-forward, 그렇지 않으면 두 부모를 가진 "merge commit"이 새로 만들어진다.

### rebase — 커밋을 뽑아서 다른 자리에 쌓기

브랜치의 커밋들을 뽑아서 다른 커밋 뒤에 다시 쌓는다. 히스토리가 한 줄로 정리되어 로그가 깔끔해진다.

```bash
git checkout bugFix
git rebase main            # bugFix 커밋들을 main 끝으로 재배치
git rebase -i HEAD~4       # 최근 4개 커밋을 대화형으로 편집
```

이미 다른 사람과 공유한 커밋에는 rebase 하지 않는다. 히스토리가 바뀌어서 같이 작업하는 사람의 기록과 어긋난다.

### reset — 이름표 되감기

브랜치 이름표를 과거 커밋으로 옮긴다. "그 커밋 이후를 안 한 셈 치자"에 가깝다.

```bash
git reset --soft <커밋>     # 이름표만 이동, 변경 내용 스테이지에 유지
git reset --mixed <커밋>    # 이름표 + 스테이지 초기화 (기본)
git reset --hard <커밋>     # 이름표 + working tree까지 되돌림 (파괴적)
```

로컬 브랜치 한정. 이미 푸시된 브랜치에는 쓰지 않는다.

### revert — 되돌림을 기록으로 남기기

해당 커밋의 변경을 되돌리는 **새 커밋**을 만든다. 히스토리를 바꾸지 않기 때문에 공유 브랜치에서도 안전하다.

```bash
git revert <커밋>
```

### cherry-pick — 특정 커밋만 복사

다른 브랜치의 커밋 한두 개만 현재 브랜치로 가져올 때 쓴다.

```bash
git cherry-pick <커밋1> <커밋2>
```

## 상대 참조

커밋을 해시로 지정하는 대신 HEAD 기준으로 상대 지정할 수 있다.

- `HEAD^` — 부모 커밋 (한 단계 위)
- `HEAD~3` — 세 단계 위
- `HEAD^2` — 머지 커밋의 두 번째 부모

```bash
git checkout HEAD~2             # HEAD 두 단계 위로 이동
git branch -f main HEAD~3       # main 이름표를 HEAD 세 단계 위로 강제 이동
```

해시는 앞 4~7글자만 입력해도 인식한다. (`git checkout fed2...` → `git checkout fed2`)

## 로그 읽기

자주 쓰는 log / diff / show 조합.

```bash
git log                                        # 기본
git log --oneline                              # 한 줄씩
git log --graph --decorate --oneline           # 그래프 + 브랜치/태그 표시
git log --all --graph --decorate --oneline     # 모든 브랜치 함께
git diff                                       # working tree 변경분
git diff <A>..<B>                              # 두 커밋 간 변경분
git show <커밋>                                # 특정 커밋 상세
git status                                     # 현재 상태
```

## 헷갈렸던 지점

### rebase vs merge — 언제 무엇을 쓰나

- 내 개인 브랜치에서 main의 최신 변경을 반영할 때 → **rebase**
- 최종적으로 main에 반영할 때 → **merge** (또는 squash-merge)

한 줄 규칙: "히스토리를 바꿔도 되는 내 브랜치 안에선 rebase, 공유 브랜치로 들어갈 땐 merge."

### detached HEAD

특정 커밋을 체크아웃하면 HEAD가 브랜치가 아니라 커밋을 직접 가리킨다. 여기서 커밋을 만들면 어떤 브랜치에도 속하지 않은 "떠 있는 커밋"이 되고, 다른 브랜치로 옮기면 찾기 어려워진다. 실험을 하려면 `git checkout -b experiment <커밋>`처럼 브랜치를 하나 만들어 붙이는 게 안전하다.

### CRLF 경고

```
warning: LF will be replaced by CRLF
```

Windows는 `CRLF`, mac/Linux는 `LF`를 줄바꿈으로 쓴다. Git은 커밋할 때 `CRLF`를 `LF`로 바꾸고 체크아웃할 때 반대로 돌려주는 기능이 있다.

```bash
git config --global core.autocrlf true   # Windows
git config --global core.autocrlf input  # mac/Linux
```

## 참고

- [Learn Git Branching](https://learngitbranching.js.org/) — 브랜치·rebase·reset을 시각적으로 연습하기 좋다. (이 글의 주 출처)
- [Pro Git Book](https://git-scm.com/book) — 공식 레퍼런스.
