import { getPosts } from '../data/posts';
import { site } from '../data/site';

const x = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

export async function GET({ site: base }: { site: URL }) {
  const items = (await getPosts()).map((p) => {
    const url = new URL(p.url, base).href;
    return `<item><title>${x(p.title)}</title><link>${url}</link><guid>${url}</guid><pubDate>${p.date.toUTCString()}</pubDate><description>${x(p.desc)}</description></item>`;
  });
  return new Response(
    `<?xml version="1.0" encoding="utf-8"?><rss version="2.0"><channel><title>${x(site.title)}</title><link>${base.href}</link><description>${x(site.description)}</description><language>ko</language>${items.join('')}</channel></rss>`,
    { headers: { 'Content-Type': 'application/rss+xml; charset=utf-8' } },
  );
}
