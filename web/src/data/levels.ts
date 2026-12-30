/** 이해 수준. Obsidian 노트의 속성이나 글 머리의 level 에 1~4 로 적는다. [이름, 영어 이름, 설명] */
export const LEVELS = [
  ['학습·정리', 'Familiar', '개념과 원리를 학습하고 정리했다.'],
  ['데모 구현', 'PoC', '테스트 환경에서 데모와 프로토타입을 돌려 봤다.'],
  ['직접 구현', 'Hands-on', '내부를 직접 구현하고 에러를 디버깅해 해결했다.'],
  ['운영', 'Production', '내부 원리와 구조를 직접 통제하며 실서비스를 운영한다.'],
];
/** 단계별 색, 점의 크기, 불빛의 색 · 반지름 · 세기. 0 은 수준을 적지 않은 글과 노트다. 불처럼 붉은색에서 흰색으로 뜨거워진다. */
export const LEVEL_COLOR = ['#8a6a4b', '#a4573a', '#ee6a2c', '#ffd34f', '#ffffff'];
export const LEVEL_SIZE = [3.6, 4.4, 5.4, 6.2, 7.4];
export const LEVEL_GLOW = ['', '170,80,50', '240,95,35', '255,190,60', '255,226,170'];
export const LEVEL_REACH = [0, 26, 54, 92, 150];
export const LEVEL_LIGHT = [0, .14, .24, .27, .34];
