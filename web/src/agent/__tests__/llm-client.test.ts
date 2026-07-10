/**
 * llm-client.test — drives {@link AnthropicClient} with a MOCK fetch (no network). Asserts: the request
 * URL + headers (incl. `anthropic-dangerous-direct-browser-access`), the `AGENT_TOOLS` → `input_schema`
 * tool mapping, parsing a canned response with BOTH a text and a `tool_use` block into
 * `{text, toolUses, stopReason}`, that a 401 throws a clear error that does NOT contain the key, and the
 * factory's provider gating.
 */
import { describe, it, expect } from 'vitest';
import {
    AnthropicClient, makeLlmClient, ANTHROPIC_MESSAGES_URL, ANTHROPIC_VERSION,
    type FetchImpl, type LlmMessage,
} from '../llm-client';
import { AGENT_TOOLS } from '../../../../ts/agent/tools';

const SECRET = 'sk-super-secret-key-123';

/** A recorded call to the mock fetch. */
interface Recorded { url: string; init: RequestInit }

/** Build a mock fetch that records the call and returns a canned JSON Response. */
function mockFetch(status: number, jsonBody: unknown): { fetchImpl: FetchImpl; calls: Recorded[] } {
    const calls: Recorded[] = [];
    const fetchImpl: FetchImpl = async (url, init) => {
        calls.push({ url, init });
        return new Response(JSON.stringify(jsonBody), {
            status,
            headers: { 'content-type': 'application/json' },
        });
    };
    return { fetchImpl, calls };
}

const userMsg = (text: string): LlmMessage[] => [{ role: 'user', content: [{ type: 'text', text }] }];

describe('AnthropicClient.chat', () => {
    it('sends the right URL, headers (incl. direct-browser-access), and maps AGENT_TOOLS into input_schema tools', async () => {
        const { fetchImpl, calls } = mockFetch(200, {
            content: [{ type: 'text', text: 'hi' }],
            stop_reason: 'end_turn',
        });
        const client = new AnthropicClient(SECRET, { fetchImpl });

        await client.chat(userMsg('hello'), AGENT_TOOLS, { system: 'be terse' });

        expect(calls).toHaveLength(1);
        const { url, init } = calls[0];
        expect(url).toBe(ANTHROPIC_MESSAGES_URL);
        expect(init.method).toBe('POST');

        const headers = init.headers as Record<string, string>;
        expect(headers['x-api-key']).toBe(SECRET);
        expect(headers['anthropic-version']).toBe(ANTHROPIC_VERSION);
        expect(headers['anthropic-dangerous-direct-browser-access']).toBe('true');
        expect(headers['content-type']).toBe('application/json');

        const body = JSON.parse(init.body as string);
        expect(body.model).toBeTruthy();
        expect(body.max_tokens).toBeGreaterThan(0);
        expect(body.system).toBe('be terse');
        expect(body.messages).toEqual(userMsg('hello'));

        // Tools mapped: descriptor.inputSchema → Anthropic input_schema; names preserved.
        expect(body.tools).toHaveLength(AGENT_TOOLS.length);
        expect(body.tools.map((t: { name: string }) => t.name)).toEqual(AGENT_TOOLS.map((t) => t.name));
        for (let i = 0; i < AGENT_TOOLS.length; i++) {
            expect(body.tools[i].description).toBe(AGENT_TOOLS[i].description);
            expect(body.tools[i].input_schema).toEqual(AGENT_TOOLS[i].inputSchema);
            // The Anthropic shape uses input_schema, not the descriptor's inputSchema key.
            expect(body.tools[i].inputSchema).toBeUndefined();
        }
    });

    it('parses a response with BOTH a text block and a tool_use block', async () => {
        const { fetchImpl } = mockFetch(200, {
            content: [
                { type: 'text', text: 'Let me look that up.' },
                { type: 'tool_use', id: 'toolu_1', name: 'list_models', input: { category: 'tree-prior' } },
            ],
            stop_reason: 'tool_use',
        });
        const client = new AnthropicClient(SECRET, { fetchImpl });

        const res = await client.chat(userMsg('list tree priors'), AGENT_TOOLS);

        expect(res.text).toBe('Let me look that up.');
        expect(res.stopReason).toBe('tool_use');
        expect(res.toolUses).toEqual([
            { id: 'toolu_1', name: 'list_models', input: { category: 'tree-prior' } },
        ]);
    });

    it('a pure-text response has undefined text? no — text set, empty toolUses', async () => {
        const { fetchImpl } = mockFetch(200, {
            content: [{ type: 'text', text: 'done' }],
            stop_reason: 'end_turn',
        });
        const res = await new AnthropicClient(SECRET, { fetchImpl }).chat(userMsg('hi'), []);
        expect(res.text).toBe('done');
        expect(res.toolUses).toEqual([]);
        expect(res.stopReason).toBe('end_turn');
    });

    it('a 401 throws a clear error that does NOT contain the key', async () => {
        const { fetchImpl } = mockFetch(401, { error: { message: 'invalid x-api-key' } });
        const client = new AnthropicClient(SECRET, { fetchImpl });

        await expect(client.chat(userMsg('hi'), AGENT_TOOLS)).rejects.toThrow();
        try {
            await client.chat(userMsg('hi'), AGENT_TOOLS);
            throw new Error('should have thrown');
        } catch (e) {
            const message = (e as Error).message;
            expect(message).toContain('401');
            expect(message).not.toContain(SECRET);       // the key must never leak into the error
        }
    });

    it('a 429 throws a clear rate-limit error without the key', async () => {
        const { fetchImpl } = mockFetch(429, { error: { message: 'rate limit exceeded' } });
        const client = new AnthropicClient(SECRET, { fetchImpl });
        await expect(client.chat(userMsg('hi'), [])).rejects.toThrow(/429/);
        try {
            await client.chat(userMsg('hi'), []);
        } catch (e) {
            expect((e as Error).message).not.toContain(SECRET);
        }
    });

    it('rejects construction with an empty key', () => {
        expect(() => new AnthropicClient('')).toThrow(/key/i);
    });
});

describe('makeLlmClient', () => {
    it('builds an AnthropicClient for anthropic', () => {
        const { fetchImpl } = mockFetch(200, { content: [], stop_reason: 'end_turn' });
        const client = makeLlmClient('anthropic', SECRET, { fetchImpl });
        expect(client.provider).toBe('anthropic');
        expect(client).toBeInstanceOf(AnthropicClient);
    });

    it('throws a clear "not yet supported" for other providers', () => {
        expect(() => makeLlmClient('openai', SECRET)).toThrow(/not yet supported/i);
    });
});
