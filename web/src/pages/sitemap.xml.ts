import { getPosts, getArchive } from '../data/posts';

export async function GET({ site: base }: { site: URL }) {
  const urls = ['/', '/posts/', '/posts/map/', '/apps/', '/about/', '/about/en/', ...[...(await getPosts()), ...(await getArchive())].flatMap((p) => (p.en ? [p.url, p.en.url] : [p.url]))];
  return new Response(
    `<?xml version="1.0" encoding="utf-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${urls.map((u) => `<url><loc>${new URL(u, base).href}</loc></url>`).join('')}</urlset>`,
    { headers: { 'Content-Type': 'application/xml; charset=utf-8' } },
  );
}
