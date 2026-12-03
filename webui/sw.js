const shellCache = 'yui-mobile-shell-v1';
const shellPaths = new Set(['/m', '/manifest.json']);

self.addEventListener('install', event => {
  event.waitUntil(caches.open(shellCache).then(cache => cache.addAll([...shellPaths])));
});

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(key => key.startsWith('yui-mobile-shell-') && key !== shellCache)
      .map(key => caches.delete(key)));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', event => {
  const { request } = event;
  const url = new URL(request.url);
  if (request.method !== 'GET' || url.origin !== self.location.origin || !shellPaths.has(url.pathname)) return;
  if ((request.headers.get('Accept') || '').toLowerCase().includes('text/event-stream')) return;

  event.respondWith((async () => {
    const cache = await caches.open(shellCache);
    try {
      const response = await fetch(request);
      if (response.ok && !response.redirected) {
        // Use the canonical path so pairing codes never become cache keys.
        await cache.put(url.pathname, response.clone()).catch(() => {});
      }
      return response;
    } catch (error) {
      const cached = await cache.match(url.pathname);
      if (cached) return cached;
      throw error;
    }
  })());
});
