/**
 * mcp-server.test.ts — the Layer-2 MCP stdio server (Host A) for the agentic interface.
 *
 * Exercises the real `@modelcontextprotocol/sdk` protocol over an in-memory linked transport (no
 * stdio needed): a Client lists the tools (expects the four v1 tools) and calls `list_models` +
 * `check_composition`, asserting the dispatched Layer-1 results come back through the MCP envelope.
 */
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { createMcpServer, MCP_SERVER_INFO } from '../mcp/server';

/** Spin up the server + a connected client over a linked in-memory transport pair. */
async function connectedClient(): Promise<{ client: Client; close: () => Promise<void> }> {
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    const server = createMcpServer();
    const client = new Client({ name: 'test-client', version: '0.0.0' });
    await Promise.all([server.connect(serverTransport), client.connect(clientTransport)]);
    return { client, close: async () => { await client.close(); await server.close(); } };
}

/** Parse the JSON text payload of a tools/call result. */
function parseToolResult(result: { content: Array<{ type: string; text?: string }> }): unknown {
    const block = result.content.find((c) => c.type === 'text');
    expect(block?.text).toBeDefined();
    return JSON.parse(block!.text!);
}

describe('mcp/server — tools/list', () => {
    it('advertises the read/build + run-lifecycle tools, each with a JSON-Schema input', async () => {
        const { client, close } = await connectedClient();
        try {
            const { tools } = await client.listTools();
            expect(tools.map((t) => t.name).sort()).toEqual(
                ['build_run', 'check_composition', 'describe_model', 'get_diagnostics', 'import_beast', 'launch', 'list_models', 'stop', 'summarize_results'],
            );
            for (const t of tools) {
                expect(typeof t.description).toBe('string');
                expect((t.inputSchema as { type?: string }).type).toBe('object');
            }
        } finally {
            await close();
        }
    });
});

describe('mcp/server — tools/call', () => {
    it('dispatches list_models and returns the catalogue (filtered by category)', async () => {
        const { client, close } = await connectedClient();
        try {
            const result = await client.callTool({ name: 'list_models', arguments: { category: 'tree-prior' } });
            const models = parseToolResult(result as never) as Array<{ name: string; category: string }>;
            expect(models.length).toBeGreaterThan(0);
            expect(models.every((m) => m.category === 'tree-prior')).toBe(true);
            expect(models.map((m) => m.name)).toContain('yule-tree-prior');
        } finally {
            await close();
        }
    });

    it('dispatches check_composition and returns the legality verdict (two factors clash)', async () => {
        const { client, close } = await connectedClient();
        try {
            const result = await client.callTool({ name: 'check_composition', arguments: { activePlugins: ['gtr', 'cat'] } });
            const verdict = parseToolResult(result as never) as { ok: boolean; violations: Array<{ code: string }> };
            expect(verdict.ok).toBe(false);
            expect(verdict.violations.map((v) => v.code)).toContain('exclusive-group');
        } finally {
            await close();
        }
    });

    it('returns an isError result (not a thrown protocol error) for an unknown tool', async () => {
        const { client, close } = await connectedClient();
        try {
            const result = await client.callTool({ name: 'not_a_tool', arguments: {} }) as { isError?: boolean; content: Array<{ text?: string }> };
            expect(result.isError).toBe(true);
            expect(result.content[0].text).toMatch(/unknown tool/);
        } finally {
            await close();
        }
    });

    it('reports the server identity', () => {
        expect(MCP_SERVER_INFO.name).toBe('evolmoves');
    });

    it('runs a launch → get_diagnostics round-trip over the in-process run host', async () => {
        const INLINE_STK = [
            '# STOCKHOLM 1.0',
            '#=GF NH ((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;',
            'a         ACGTA',
            'b         ACGTA',
            'c         AGGTC',
            'd         AGGTC',
            '//',
            '',
        ].join('\n');
        const tick = (): Promise<void> => new Promise((r) => setImmediate(r));
        const { client, close } = await connectedClient();
        try {
            const launched = parseToolResult(await client.callTool({
                name: 'launch',
                arguments: { activePlugins: [], inputData: INLINE_STK, alphabet: 'dna', optionValues: { iterations: '30', thinning: '2', burnIn: '0', seed: '1' } },
            }) as never) as { runId: string };
            expect(launched.runId).toMatch(/^run-/);

            let diag = { status: 'running', iter: 0, totalIters: 0 };
            for (let i = 0; i < 200_000; i++) {
                diag = parseToolResult(await client.callTool({ name: 'get_diagnostics', arguments: { runId: launched.runId } }) as never) as typeof diag;
                if (diag.status !== 'running') break;
                await tick();
            }
            expect(diag.status).toBe('done');
            expect(diag.iter).toBe(30);
            expect(diag.totalIters).toBe(30);
        } finally {
            await close();
        }
    }, 30_000);
});
