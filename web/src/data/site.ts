import iconLantern from '../assets/icon-lantern.png';
import iconBrainware from '../assets/brainware.jpg';

export const apps = [
  {
    key: 'lantern', name: 'Lantern', kind: 'macOS 메뉴바 앱', version: '1.0.6',
    since: '2026-04-01', sinceLabel: '2026년 4월', made: 'Swift, SwiftUI, SwiftData',
    line: '내 일에만 집중하세요',
    body: '집중 타이머, 기록, 앱 사용 통계, 뉴스 요약, 목표 관리를 메뉴바 한 자리에 모았다. 정보를 찾고 정리하는 일은 Mac 안의 AI가 맡고, 기록은 기기 안에 남는다.',
    link: 'https://jungjihyuk.github.io/lantern-support/', linkText: 'Lantern 안내 보기',
    command: '', icon: iconLantern,
  },
  {
    key: 'lanternspec', name: 'LanternSpec', kind: '명세 주도 개발 도구', version: '0.6.5',
    since: '2026-10-27', sinceLabel: '2026년 10월', made: 'Python, uv',
    line: '모르는 것은 밝히고, 걸어온 길은 보여 준다',
    body: 'AI 에이전트와 개발할 때 아이디어, 기획, 설계, 할 일, 구현을 익숙한 문서로 남긴다. AI가 쓴 기술을 내 노트와 견주어 무엇을 새로 배워야 하는지도 알려 준다.',
    link: 'https://github.com/Jungjihyuk/LanternSpec', linkText: 'GitHub에서 보기',
    command: 'uv tool install lanternspec', icon: null,
  },
  {
    key: 'brainware', name: 'Brainware', kind: 'MCP 서버', version: '0.3.2',
    since: '2026-11-25', sinceLabel: '2026년 11월', made: 'Python, MCP',
    line: 'AI가 소프트웨어를 만들 때, 나는 브레인웨어를 키운다',
    body: 'Obsidian과 Notion 노트를 읽어 개념마다 얼마나 이해했는지 가늠하고, 부족한 곳을 복습 질문으로 되묻는다. 노트는 읽기만 한다.',
    link: 'https://github.com/Jungjihyuk/Brainware', linkText: 'GitHub에서 보기',
    command: 'uvx --from brainware brainware init', icon: iconBrainware,
  },
];

// 첫 화면의 '다음 걸음'과 앱 페이지의 쓸 예정 목록. 제목만 보이고 글로 이어지지 않는다. // 로 가린 줄은 보이지 않는다. 글을 올리면 그 줄을 지운다.
export const planned: { app?: string; cat: string; title: string }[] = [
  { cat: 'Use', title: 'Claude Opus 5.6의 사전학습 연구 제한, 찬성하지만 아쉬운 점' },
  // { app: 'lantern', cat: 'Build', title: '물리적 외래키 대신 논리적 UUID를 쓴 이유' },
  // { app: 'lantern', cat: 'Build', title: 'AI의 대답과 앱의 실제 결과가 어긋날 때' },
  // { app: 'lanternspec', cat: 'Use', title: 'OpenSpec과 Spec Kit 비교' },
  // { app: 'brainware', cat: 'Learn', title: 'MCP와 Tool Calling의 차이' },
];

// 글과 앱 말고 걸어온 길에 남길 일.
export const milestones = [
  { date: '2024-07-01', title: '팀 프로젝트로 RingChat 개발', sub: '2024년 7월 · 링크 기반 챗봇', link: 'https://github.com/Jungjihyuk' },
];

export const site = {
  title: '점등인의 블로그',
  description: 'AI를 실제 일에 적용하는 방법을 찾는 점등인의 개발 블로그입니다. 만든 과정과 그때 배운 지식을 연결합니다.',
  github: 'https://github.com/Jungjihyuk',
  email: 'wlgur278@gmail.com',
  linkedin: 'https://www.linkedin.com/in/jihyeok278/',
  ga: 'G-HJFS4EXLRJ',
};
