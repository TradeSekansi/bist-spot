// Only cache the public shell. Never intercept API requests or PIN headers.
const version = 'bist-shell-3.6-0';
const files = ['/', '/manifest.json', '/icon.svg', '/assets/ui.css', '/assets/fonts.css',
  ...['ibm-plex-sans','jetbrains-mono'].flatMap(font =>
    ['latin','latin-ext'].map(set => '/assets/'+font+'-'+set+'-wght-normal.woff2'))];
self.addEventListener('install', e => e.waitUntil((async () => {
  const store = await caches.open(version);
  await store.addAll(files.map(path => new Request(path,{cache:'reload'})));
  await self.skipWaiting();
})()));
self.addEventListener('activate', e => e.waitUntil((async () => {
  for (const name of await caches.keys())
    if (name.startsWith('bist-shell-') && name !== version) await caches.delete(name);
  await self.clients.claim();
})()));
self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== self.location.origin ||
      !files.includes(url.pathname) || e.request.headers.has('X-App-Pin')) return;
  e.respondWith(caches.open(version).then(async store =>
    (await store.match(url.pathname)) || fetch(e.request)));
});
