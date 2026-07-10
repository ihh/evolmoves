/**
 * agent-loop — the framework-agnostic, client-side agentic loop for the in-browser EvolMoves assistant
 * (Host B increment 3; `doc/archive/evolbrew-agentic-interface.md` §2 the loop, §4 tools, §6/§10 rails).
 *
 * It ties the shipped pieces together: it drives an {@link LlmClient} (increment 2, `./llm-client`),
 * advertises the {@link AGENT_TOOLS} surface, dispatches each requested tool through the host-agnostic
 * {@link callAgentTool} (`ts/agent/tools`) — passing an injected {@link RunHost} (the browser
 * {@link WorkerRunHost}, increment 1) so the run-lifecycle tools drive the in-browser WASM kernel — and
 * feeds the tool results back to the model until it produces a natural (tool-free) end turn.
 *
 * This module is UI-FRAMEWORK-FREE (no React, no DOM): it emits {@link AgentEvent}s through an `onEvent`
 * callback so the panel (`../panels/AgentPanel`) can render the transcript, and it is unit-testable with a
 * mock client + mock host (no network — see `__tests__/agent-loop.test.ts`).
 *
 * SAFETY (§6/§10): the loop is CLOSED-WORLD — it can only call the fixed {@link AGENT_TOOLS} set, all of
 * which are grounded in the plugin registry.  A LOCAL run LAUNCH is autonomous (the user's own compute),
 * but there are NO ledger tools on the surface, so the agent physically cannot post to the shared
 * crowdsourcing ledger — posting stays human-gated in the UI.  A tool that throws is NEVER allowed to
 * throw out of the loop: its error is turned into an `is_error` tool result and fed back to the model, so
 * the agent can recover or explain.  A runaway (always-tool-calling) model is bounded by a max-iterations
 * cap, and an {@link AbortSignal} stops the loop cleanly.
 */

import { AGENT_TOOLS, callAgentTool, type RunHost } from '../../../ts/agent/tools';
import type {
    LlmClient, LlmMessage, LlmResponse, LlmContentBlock, ToolResultBlock,
} from './llm-client';

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Events + dependencies
// ─────────────────────────────────────────────────────────────────────────────────────────────

/** One observable step of a turn, emitted through `onEvent` so a UI can render the transcript live. */
export type AgentEvent =
    | { type: 'assistant-text'; text: string }
    | { type: 'tool-call'; id: string; name: string; input: unknown }
    | { type: 'tool-result'; id: string; name: string; result: unknown; isError: boolean }
    | { type: 'done'; stopReason: string }
    | { type: 'error'; message: string };

/** The (injected, mockable) collaborators one turn needs. */
export interface AgentDeps {
    /** The provider client that talks to the LLM (built from the pasted key). */
    client: LlmClient;
    /** The browser run executor the run-lifecycle tools dispatch to (the user's own compute). */
    runHost: RunHost;
    /** Sink for the live transcript events (never throws out of the loop). */
    onEvent: (e: AgentEvent) => void;
    /** Cancels the in-flight turn: an abort stops the loop cleanly (no `error` event). */
    signal?: AbortSignal;
    /** Runaway guard: the max number of LLM round-trips in one turn (defaults to {@link AGENT_MAX_ITERATIONS}). */
    maxIterations?: number;
}

/** The default runaway cap: at most this many LLM round-trips (chat calls) per user turn. */
export const AGENT_MAX_ITERATIONS = 25;

// ─────────────────────────────────────────────────────────────────────────────────────────────
// System prompt — grounds the agent (closed-world, registry-bound, ledger-safe)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/**
 * The system prompt that grounds the assistant.  Kept tight and accurate: closed-world (only the tools),
 * registry-grounded (never invent model names), transparent (explain choices), and explicit that a local
 * run launch is fine but there is NO ledger posting on this surface.
 */
export const SYSTEM_PROMPT = [
    'You are the EvolMoves in-browser assistant. EvolMoves does joint Bayesian MCMC inference of',
    'phylogenetic trees and multiple sequence alignments, with a composable catalogue of substitution,',
    'indel, clock, tree-prior, and phylodynamic models.',
    '',
    'You help the user compose, validate, launch, and monitor an analysis — ONLY through the provided',
    'tools. You have no other capabilities. In order, you can:',
    '- list_models / describe_model: browse the model catalogue and read a model\'s parameters, its',
    '  composition constraints, required inputs, and outputs.',
    '- check_composition: validate a set of chosen models + option values for legality (exclusive-group',
    '  clashes, conflicts, required groups, alphabet mismatches, missing inputs) before doing anything.',
    '- import_beast: convert a pasted BEAST XML analysis into an EvolMoves configuration, reporting any',
    '  constructs that have no equivalent (surface those, never silently drop them).',
    '- build_run: assemble a runnable manifest from a legal configuration (builds only; does not launch).',
    '- launch / get_diagnostics / stop / summarize_results: start an MCMC run in THIS browser, poll its',
    '  progress and mixing, cancel it, and decode its consensus tree + alignment.',
    '',
    'Rules you must follow:',
    '- Closed world: choose models ONLY from what list_models returns. NEVER invent or guess a model,',
    '  parameter, or option name. If unsure, call list_models / describe_model first.',
    '- Validate before you build or launch: run check_composition and surface any violations plainly',
    '  rather than working around them.',
    '- Explain your choices: say which models you picked and why, and what each run needs and produces.',
    '- Launching a run here uses the user\'s OWN compute in their browser, so you may launch and stop runs',
    '  without asking for confirmation. Still tell the user what you are about to run.',
    '- You CANNOT publish or post results to any shared ledger — there are no tools for that, and posting',
    '  is human-gated in the UI. Never claim to have contributed, posted, or shared a result to a ledger,',
    '  leaderboard, or server.',
    '- Ask a brief clarifying question when the user\'s intent or data is ambiguous, instead of guessing.',
].join('\n');

// ─────────────────────────────────────────────────────────────────────────────────────────────
// The loop
// ─────────────────────────────────────────────────────────────────────────────────────────────

/**
 * Run ONE user turn to completion: append the user's message, then repeatedly call the model, dispatch any
 * tools it requests, and feed the results back — until the model produces a tool-free end turn (natural
 * completion), the runaway cap is hit, an error occurs, or the signal aborts.  Emits {@link AgentEvent}s
 * through `deps.onEvent` in order (assistant text → per-tool call/result → done), and RETURNS the updated
 * conversation history (a NEW array; the input `history` is not mutated) so the caller can thread it into
 * the next turn.
 *
 * The loop never throws for a tool error — it converts the error into an `is_error` tool result and lets
 * the model react.  It never throws for an LLM/network error either — it emits an `error` event and stops.
 */
export async function runAgentTurn(
    userInput: string,
    history: LlmMessage[],
    deps: AgentDeps,
): Promise<LlmMessage[]> {
    const { client, runHost, onEvent, signal } = deps;
    const maxIterations = deps.maxIterations ?? AGENT_MAX_ITERATIONS;

    // Work on a copy so a caller can keep the prior history if the turn aborts/errors partway.
    const msgs: LlmMessage[] = [...history, { role: 'user', content: [{ type: 'text', text: userInput }] }];

    let iterations = 0;
    // eslint-disable-next-line no-constant-condition
    while (true) {
        if (signal?.aborted) return msgs;                        // clean stop — no event
        if (iterations >= maxIterations) {
            onEvent({ type: 'error', message: `Agent stopped: reached the maximum of ${maxIterations} tool-use rounds in one turn.` });
            return msgs;
        }
        iterations++;

        // 1. Ask the model.
        let resp: LlmResponse;
        try {
            resp = await client.chat(msgs, AGENT_TOOLS, { system: SYSTEM_PROMPT, signal });
        } catch (e) {
            // An abort is a clean stop; anything else surfaces as an error event (never thrown out).
            if (signal?.aborted || (e as { name?: string }).name === 'AbortError') return msgs;
            onEvent({ type: 'error', message: (e as Error).message ?? String(e) });
            return msgs;
        }

        // 2. Record the assistant turn (text + any tool-use requests) — the exact blocks the provider's
        //    tool protocol needs to accept the tool_result messages we send back next.
        const assistantContent: LlmContentBlock[] = [];
        if (resp.text) {
            assistantContent.push({ type: 'text', text: resp.text });
            onEvent({ type: 'assistant-text', text: resp.text });
        }
        for (const tu of resp.toolUses) {
            assistantContent.push({ type: 'tool_use', id: tu.id, name: tu.name, input: tu.input });
        }
        if (assistantContent.length > 0) msgs.push({ role: 'assistant', content: assistantContent });

        // 3. No tools requested ⇒ a natural end turn: we are done.
        if (resp.toolUses.length === 0) {
            onEvent({ type: 'done', stopReason: resp.stopReason });
            return msgs;
        }

        // 4. Dispatch each requested tool; collect the results as one user(tool_result) message.
        const resultBlocks: ToolResultBlock[] = [];
        for (const tu of resp.toolUses) {
            onEvent({ type: 'tool-call', id: tu.id, name: tu.name, input: tu.input });
            let result: unknown;
            let isError = false;
            try {
                result = await callAgentTool(tu.name, asArgs(tu.input), runHost);
            } catch (e) {
                isError = true;
                result = (e as Error).message ?? String(e);
            }
            onEvent({ type: 'tool-result', id: tu.id, name: tu.name, result, isError });
            resultBlocks.push({
                type: 'tool_result',
                tool_use_id: tu.id,
                content: typeof result === 'string' ? result : safeStringify(result),
                is_error: isError,
            });
        }
        msgs.push({ role: 'user', content: resultBlocks });
        // 5. Loop: let the model react to the tool results.
    }
}

/** Coerce a model-supplied tool input into the `Record<string, unknown>` args `callAgentTool` expects. */
function asArgs(input: unknown): Record<string, unknown> {
    return input && typeof input === 'object' ? (input as Record<string, unknown>) : {};
}

/** JSON-stringify a tool result for the model, degrading gracefully if it is not serializable. */
function safeStringify(value: unknown): string {
    try { return JSON.stringify(value); } catch { return String(value); }
}
