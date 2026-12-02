export interface SseEvent {
  event: string;
  data: any;
}

/** One SSE frame: its `event:` name and the JSON of its `data:` lines. */
export function parseSseEvent(raw: string): SseEvent | null {
  let event = 'message';
  const data: string[] = [];
  for (const line of raw.split('\n')) {
    const clean = line.replace(/\r$/, '');
    if (clean.startsWith('event:')) event = clean.slice(6).trim();
    else if (clean.startsWith('data:')) data.push(clean.slice(5).trimStart());
  }
  if (!data.length) return null;
  try {
    return { event, data: JSON.parse(data.join('\n')) };
  } catch {
    return null;
  }
}

/** SSE frames from a fetch body, split on blank lines. */
export async function* readSse(
  body: ReadableStream<Uint8Array>
): AsyncGenerator<SseEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary = buffer.indexOf('\n\n');
      while (boundary !== -1) {
        const parsed = parseSseEvent(buffer.slice(0, boundary));
        buffer = buffer.slice(boundary + 2);
        if (parsed) yield parsed;
        boundary = buffer.indexOf('\n\n');
      }
    }
    const tail = parseSseEvent(buffer);
    if (tail) yield tail;
  } finally {
    reader.releaseLock();
  }
}
