// Shows "your video is ready" alerts. It does not store or serve any pages.
self.addEventListener('install', () => self.skipWaiting())
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()))

self.addEventListener('push', (e) => {
  const d = e.data ? e.data.json() : {}
  e.waitUntil(self.registration.showNotification(d.title || 'Keemography', {
    body: d.body || '', icon: '/icon-192.png', tag: d.job_id, data: { jobId: d.job_id },
  }))
})

self.addEventListener('notificationclick', (e) => {
  e.notification.close()
  const id = e.notification.data?.jobId
  const url = id ? `/?job=${encodeURIComponent(id)}` : '/'
  e.waitUntil((async () => {
    const open = await self.clients.matchAll({ type: 'window', includeUncontrolled: true })
    if (open.length) {
      await open[0].focus()
      open[0].postMessage({ openJob: id })
    } else {
      await self.clients.openWindow(url)
    }
  })())
})
