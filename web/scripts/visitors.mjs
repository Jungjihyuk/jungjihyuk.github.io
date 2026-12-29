// GA4 에서 어제와 누적 방문자 수를 읽어 src/data/visitors.json 에 적는다. 배포할 때 GitHub 가 실행한다.
// 필요한 값: GA_PROPERTY(속성 ID, 숫자), GA_KEY(서비스 계정 열쇠 JSON). 없거나 실패하면 숫자 없이 배포한다.
import { createSign } from 'node:crypto';
import { writeFileSync } from 'node:fs';

const { GA_PROPERTY = '', GA_KEY = '' } = process.env;
const file = new URL('../src/data/visitors.json', import.meta.url);
const b64 = (v) => Buffer.from(JSON.stringify(v)).toString('base64url');

async function call(url, init) {
  const res = await fetch(url, { method: 'POST', signal: AbortSignal.timeout(20000), ...init });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(`${new URL(url).hostname} ${res.status}: ${body.error_description ?? body.error?.message ?? '알 수 없는 오류'}`);
  return body;
}

async function token() {
  let key;
  try { key = JSON.parse(GA_KEY); } catch { throw new Error('GA_KEY 가 JSON 이 아니다. 열쇠 파일의 내용을 통째로 넣는다.'); }
  const now = Math.floor(Date.now() / 1000), aud = 'https://oauth2.googleapis.com/token';
  const body = `${b64({ alg: 'RS256', typ: 'JWT' })}.${b64({ iss: key.client_email, scope: 'https://www.googleapis.com/auth/analytics.readonly', aud, iat: now, exp: now + 600 })}`;
  const assertion = `${body}.${createSign('RSA-SHA256').update(body).sign(key.private_key, 'base64url')}`;
  return (await call(aud, { body: new URLSearchParams({ grant_type: 'urn:ietf:params:oauth:grant-type:jwt-bearer', assertion }) })).access_token;
}

try {
  if (!GA_PROPERTY || !GA_KEY) {
    console.log('GA_PROPERTY 나 GA_KEY 가 없어 방문자 수를 건너뛴다.');
  } else {
    if (!/^\d+$/.test(GA_PROPERTY)) throw new Error('GA_PROPERTY 는 G- 로 시작하는 측정 ID 가 아니라 숫자로 된 속성 ID 다.');
    const report = await call(`https://analyticsdata.googleapis.com/v1beta/properties/${GA_PROPERTY}:runReport`, {
      headers: { authorization: `Bearer ${await token()}`, 'content-type': 'application/json' },
      body: JSON.stringify({
        dateRanges: [{ name: 'yesterday', startDate: 'yesterday', endDate: 'yesterday' }, { name: 'total', startDate: '2015-08-14', endDate: 'yesterday' }],
        metrics: [{ name: 'activeUsers' }],
      }),
    });
    const at = report.dimensionHeaders?.findIndex((d) => d.name === 'dateRange') ?? -1;
    const get = (name) => Number(report.rows?.find((r) => r.dimensionValues?.[at]?.value === name)?.metricValues[0].value ?? 0);
    const counts = { yesterday: get('yesterday'), total: get('total') };
    writeFileSync(file, JSON.stringify(counts) + '\n');
    console.log(`어제 ${counts.yesterday} · 누적 ${counts.total}`);
  }
} catch (e) {
  console.log(`::warning::방문자 수를 읽지 못했다. ${e.message}`);
}
