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
 * The four v1 tools (all READ-ONLY or PURE-BUILD): `list_models`, `describe_model`,
 * `check_composition`, `build_run`.  Their JSON-Schema input schemas are `AGENT_TOOLS`, projected
 * from the plugin registry (so they never drift from the CLI/UI).
 *
 * ─────────────────────────────────────────────────────────────────────────────────────────────
 * DEFERRED — NOT in v1 (scope boundary; the surface is incomplete BY DESIGN):
 *   - `launch` / `stop` / `get_diagnostics` / `summarize_results` — need the CLI-run host
 *     (a running-chain lifecycle) → MCP increment 2.
 *   - `import_beast` — needs `beastToBuilderConfig` (BEAST XML → BuilderConfig) → a separate track.
 *
 * SAFETY RAIL (§6/§10): the v1 tools have NO side effects.  When the deferred write tools land,
 * any ledger-write or run-launch MUST be HUMAN-GATED — the agent PROPOSES, a human CONFIRMS before
 * anything executes or is posted to the crowdsourcing ledger.  This server exposes no autonomous
 * side-effecting capability, and increment 2 inherits that rule.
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

/** Server identity (name/version reported to the MCP client at initialize). */
export const MCP_SERVER_INFO = { name: 'evolmoves', version: '1.0.0' } as const;

/**
 * Construct the MCP {@link Server}, register the two tool request handlers (tools/list, tools/call),
 * and return it UNCONNECTED — the caller attaches a transport (`StdioServerTransport` in production;
 * `InMemoryTransport` in tests).  Both handlers dispatch to the Layer-1 `callAgentTool`.
 */
export function createMcpServer(): Server {
    const server = new Server(MCP_SERVER_INFO, { capabilities: { tools: {} } });

    // tools/list — the four v1 tool descriptors (JSON-Schema input), straight from Layer 1.
    server.setRequestHandler(ListToolsRequestSchema, async () => ({
        tools: AGENT_TOOLS.map((t) => ({
            name: t.name,
            description: t.description,
            inputSchema: t.inputSchema,
        })),
    }));

    // tools/call — dispatch to the host-agnostic Layer-1 function; return the result as JSON text.
    // A thrown error (unknown tool / unknown model / malformed-incomplete config) becomes an
    // `isError` tool result rather than a protocol-level failure, so the agent can read the reason.
    server.setRequestHandler(CallToolRequestSchema, async (request) => {
        const { name, arguments: args } = request.params;
        try {
            const result = callAgentTool(name, (args ?? {}) as Record<string, unknown>);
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
