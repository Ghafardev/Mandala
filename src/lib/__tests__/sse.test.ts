import { describe, expect, it } from 'vitest';
import { parseSseEvent, readSse } from '../sse';

function streamOf(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  let index = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (index < chunks.length) {
        controller.enqueue(encoder.encode(chunks[index++]));
      } else {
        controller.close();
      }
    },
  });
}

async function collect(chunks: string[]) {
  const events = [];
  for await (const event of readSse(streamOf(chunks))) {
    events.push(event);
  }
  return events;
}

describe('parseSseEvent', () => {
  it('reads the event name and parses its data', () => {
    expect(parseSseEvent('event: done\ndata: {"source":"rule"}')).toEqual({
      event: 'done',
      data: { source: 'rule' },
    });
  });

  it('defaults to the message event and tolerates CRLF line endings', () => {
    expect(parseSseEvent('data: {"a":1}\r')).toEqual({
      event: 'message',
      data: { a: 1 },
    });
  });

  it('ignores a frame without data or with unparseable data', () => {
    expect(parseSseEvent('event: ping')).toBeNull();
    expect(parseSseEvent('data: not-json')).toBeNull();
  });
});

describe('readSse', () => {
  it('yields frames split across chunks and drops an incomplete trailer', async () => {
    const events = await collect([
      'event: meta\ndata: {"model":"qwen"}\n\n',
      'event: token\ndata: {"text":"hi"}\n',
      '\nevent: token\ndata: {"text":"partial',
    ]);

    expect(events).toEqual([
      { event: 'meta', data: { model: 'qwen' } },
      { event: 'token', data: { text: 'hi' } },
    ]);
  });

  it('yields a trailing frame that ends without a blank line', async () => {
    const events = await collect(['event: done\ndata: {"ok":true}']);

    expect(events).toEqual([{ event: 'done', data: { ok: true } }]);
  });
});
