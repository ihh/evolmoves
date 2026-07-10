/**
 * mcp/server — the MCP stdio tool server (Host A) for EvolMoves's agentic interface
 * (MCP increment 1; `doc/plans/evolbrew-agentic-interface.md` §3 Layer 0, §4 tool surface, §10).
 *
 * This is LAYER 2: the thin, Node-only MCP shell over the host-agnostic Layer-1 capability API
 * (`ts/agent/tools.ts`).  It adds ONLY the `@modelcontextprotocol/sdk` transport + the tools/list
 * + tools/call envelope; every tool's actual work is `callAgentTool` in Layer 1, which a future
 * BROWSER agent (Host B) reuses without any SDK import.  Keep this module OUT of `ts/browser.ts`'s
 * barrel — the SDK + stdio transport are node-only.
 *
 * The read/build tools (READ-ONLY or PURE-BUILD): `list_models`, `describe_model`,
 * `check_composition`, `build_run`.  Increment 2 adds the run-lifecycle tools `launch`,
 * `get_diagnostics`, `stop`, `summarize_results`, which dispatch to an IN-PROCESS {@link NodeRunHost}
 * constructed here at startup (the server runs the MCMC itself — no spawned subprocess).  All tool
 * JSON-Schema inputs are `AGENT_TOOLS`, projected from the plugin registry.
 *
 * ─────────────────────────────────────────────────────────────────────────────────────────────
 * DEFERRED — NOT yet on this surface:
 *   - `import_beast` — needs `beastToBuilderConfig` (BEAST XML → BuilderConfig) → a separate track.
 *
 * SAFETY RAIL (§6/§10): LAUNCH is AUTONOMOUS — a local run is the user's own compute, so the agent
 * may start/stop runs without a human gate.  The hard human gate is reserved for LEDGER POSTING
 * (publishing a result to the shared crowdsourcing ledger) — and there are NO ledger tools here.
 * ─────────────────────────────────────────────────────────────────────────────────────────────
 */

import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import {
    CallToolRequestSchema,
    ListToolsRequestSchema,
} from '@modelcontextprotocol/sdk/types.js';
import type { Transport } from '@modelcontextprotocol/sdk/shared/transport.js';
import { AGENT_TOOLS, callAgentTool } from '../agent/tools';
import { NodeRunHost } from './run-host';

/** Server identity (name/version reported to the MCP client at initialize). */
export const MCP_SERVER_INFO = { name: 'evolmoves', version: '1.0.0' } as const;

/**
 * Construct the MCP {@link Server}, register the two tool request handlers (tools/list, tools/call),
 * and return it UNCONNECTED — the caller attaches a transport (`StdioServerTransport` in production;
 * `InMemoryTransport` in tests).  Both handlers dispatch to the Layer-1 `callAgentTool`.
 */
export function createMcpServer(): Server {
    const server = new Server(MCP_SERVER_INFO, { capabilities: { tools: {} } });
    // The in-process run host backing the run-lifecycle tools (launch/get_diagnostics/stop/
    // summarize_results).  One host per server ⇒ its run registry lives for the server's lifetime.
    const runHost = new NodeRunHost();

    // tools/list — the tool descriptors (JSON-Schema input), straight from Layer 1.
    server.setRequestHandler(ListToolsRequestSchema, async () => ({
        tools: AGENT_TOOLS.map((t) => ({
            name: t.name,
            description: t.description,
            inputSchema: t.inputSchema,
        })),
    }));

    // tools/call — dispatch to the host-agnostic Layer-1 function (run-lifecycle tools go to the
    // in-process host); return the result as JSON text.  A thrown error (unknown tool / unknown
    // model / malformed-incomplete config / not-finished run) becomes an `isError` tool result
    // rather than a protocol-level failure, so the agent can read the reason.
    server.setRequestHandler(CallToolRequestSchema, async (request) => {
        const { name, arguments: args } = request.params;
        try {
            const result = await callAgentTool(name, (args ?? {}) as Record<string, unknown>, runHost);
            return { content: [{ type: 'text' as const, text: JSON.stringify(result, null, 2) }] };
        } catch (e) {
            return {
                content: [{ type: 'text' as const, text: `Error in tool '${name}': ${(e as Error).message}` }],
                isError: true,
            };
        }
    });

    return server;
}

/** Connect a freshly-built server to the given transport (test seam: `InMemoryTransport`). */
export async function connectMcpServer(transport: Transport): Promise<Server> {
    const server = createMcpServer();
    await server.connect(transport);
    return server;
}

/** Start the server over stdio — the production entry (see `scripts/mcp-server.ts` / `npm run mcp`). */
export async function runStdioServer(): Promise<void> {
    const server = createMcpServer();
    const transport = new StdioServerTransport();
    await server.connect(transport);
    // The server now runs until the transport closes (stdin EOF); no further code needed here.
}
