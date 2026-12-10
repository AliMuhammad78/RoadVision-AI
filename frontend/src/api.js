export async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const error = new Error(typeof body?.detail === 'string' ? body.detail : `Request failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return body;
}
export function resultPath(video, frames) {
  const params = new URLSearchParams({ source: video.source });
  if (frames) params.set('max_frames', frames);
  return `/api/results/${encodeURIComponent(video.filename)}?${params}`;
}
