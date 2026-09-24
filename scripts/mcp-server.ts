#!/usr/bin/env -S npx tsx
/**
 * scripts/mcp-server.ts — the runnable entry for the EvolMoves MCP tool server (Host A).
 *
 * Starts `ts/mcp/server.ts` over stdio.  Run it via:
 *     npm run mcp
 * or directly:
 *     npx tsx scripts/mcp-server.ts
 *
 * An MCP client (e.g. Claude Desktop, or an agent framework) spawns this and speaks the MCP
 * protocol over the process's stdin/stdout.  The four v1 tools (list_models, describe_model,
 * check_composition, build_run) are all read-only / pure-build — no run is launched, nothing is
 * posted to the ledger (the human-in-the-loop rail; see ts/mcp/server.ts).
 */
import '../ts/wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { runStdioServer } from '../ts/mcp/server';

runStdioServer().catch((err) => {
    // eslint-disable-next-line no-console -- stderr is the MCP-server log channel (stdout is the protocol)
    console.error('evolmoves MCP server failed to start:', err);
    process.exit(1);
});
