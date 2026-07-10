/**
 * agent-loop.test — drives {@link runAgentTurn} with a MOCK {@link LlmClient} (scripted turns) + a MOCK
 * {@link RunHost}, so NO network and no real Worker/WASM.  Asserts: a requested tool is dispatched and its
 * result fed back; the loop terminates on a tool-free turn; events fire in order; a throwing tool yields an
 * `is_error` tool-result (not a thrown loop) and the loop keeps going; the max-iterations cap fires on a
 * pathological always-tool-calling model; and an abort stops the loop cleanly.
 */
import { describe, it, expect, vi } from 'vitest';
import { runAgentTurn, SYSTEM_PROMPT, AGENT_MAX_ITERATIONS, type AgentEvent } from '../agent-loop';
import { AGENT_TOOLS } from '../../../../ts/agent/tools';
import type { RunHost, RunDiagnostics, RunSummary } from '../../../../ts/agent/tools';
import type { LlmClient, LlmMessage, LlmResponse } from '../llm-client';

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Mocks (no network, no Worker)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/** A mock LLM client that replays a scripted list of {@link LlmResponse}s and records each `chat` call. */
class ScriptedClient implements LlmClient {
    readonly provider = 'mock';
    calls: { messages: LlmMessage[]; system?: string }[] = [];
    private i = 0;
    constructor(private readonly script: LlmResponse[], private readonly onCall?: (n: number) => void) {}
    async chat(messages: LlmMessage[], _tools: unknown, opts?: { system?: string; signal?: AbortSignal }): Promise<LlmResponse> {
        // snapshot the messages so post-hoc assertions see the history AT the time of the call
        this.calls.push({ messages: structuredClone(messages), system: opts?.system });
        this.onCall?.(this.calls.length);
        const r = this.script[Math.min(this.i, this.script.length - 1)];
        this.i++;
        return r;
    }
}

/** A do-nothing {@link RunHost} — the read/validate tools this test exercises never touch it. */
const noopHost: RunHost = {
    async launch() { return { runId: 'run-mock' }; },
    getDiagnostics(runId: string): RunDiagnostics { return { runId, status: 'running', iter: 0, totalIters: 0, acceptRate: 0 }; },
    stop() { /* no-op */ },
    summarize(runId: string): RunSummary {
        return { runId, iterations: 0, samples: 0, finalLogL: 0, consensusNewick: '', consensusAlignment: '', artifacts: [] };
    },
};

const textResp = (text: string): LlmResponse => ({ text, toolUses: [], stopReason: 'end_turn' });
const toolResp = (id: string, name: string, input: unknown, text?: string): LlmResponse => ({
    ...(text ? { text } : {}), toolUses: [{ id, name, input }], stopReason: 'tool_use',
});

/** Collect events into an array with a matching `onEvent` callback. */
function recorder(): { events: AgentEvent[]; onEvent: (e: AgentEvent) => void } {
    const events: AgentEvent[] = [];
    return { events, onEvent: (e) => events.push(e) };
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────────────────────

describe('runAgentTurn', () => {
    it('dispatches a requested tool, feeds the result back, and terminates on the text turn', async () => {
        const client = new ScriptedClient([
            toolResp('tu_1', 'check_composition', { activePlugins: [] }),
            textResp('That composition is valid — ready to build.'),
        ]);
        const { events, onEvent } = recorder();

        const history = await runAgentTurn('is an empty model valid?', [], { client, runHost: noopHost, onEvent });

        // Events fire in order: tool-call → tool-result → assistant-text → done.
        expect(events.map((e) => e.type)).toEqual(['tool-call', 'tool-result', 'assistant-text', 'done']);

        const call = events[0] as Extract<AgentEvent, { type: 'tool-call' }>;
        expect(call.name).toBe('check_composition');
        const res = events[1] as Extract<AgentEvent, { type: 'tool-result' }>;
        expect(res.isError).toBe(false);
        expect(res.result).toMatchObject({ ok: true });           // real check_composition ran
        expect((events[3] as Extract<AgentEvent, { type: 'done' }>).stopReason).toBe('end_turn');

        // The model was called twice; the SECOND call's history carries the fed-back tool_result.
        expect(client.calls).toHaveLength(2);
        expect(client.calls[0].system).toBe(SYSTEM_PROMPT);
        const secondTurn = client.calls[1].messages;
        const toolResultMsg = secondTurn.find((m) => m.content.some((b) => b.type === 'tool_result'));
        expect(toolResultMsg).toBeTruthy();
        const trBlock = toolResultMsg!.content.find((b) => b.type === 'tool_result') as { tool_use_id: string; is_error?: boolean };
        expect(trBlock.tool_use_id).toBe('tu_1');
        expect(trBlock.is_error).toBe(false);

        // Returned history ends with the final assistant text turn.
        const last = history[history.length - 1];
        expect(last.role).toBe('assistant');
        expect(last.content.some((b) => b.type === 'text')).toBe(true);
    });

    it('advertises the full AGENT_TOOLS surface to the model', async () => {
        const client = new ScriptedClient([textResp('hello')]);
        const chatSpy = vi.spyOn(client, 'chat');
        await runAgentTurn('hi', [], { client, runHost: noopHost, onEvent: () => {} });
        expect(chatSpy).toHaveBeenCalledOnce();
        expect(chatSpy.mock.calls[0][1]).toBe(AGENT_TOOLS);
    });

    it('turns a throwing tool into an is-error result and keeps going (no throw out of the loop)', async () => {
        const client = new ScriptedClient([
            // describe_model on an unknown name throws inside callAgentTool → caught → is_error result.
            toolResp('tu_bad', 'describe_model', { name: 'no-such-model-xyz' }),
            textResp('Sorry — that model does not exist; here are the real ones.'),
        ]);
        const { events, onEvent } = recorder();

        await expect(runAgentTurn('describe no-such-model-xyz', [], { client, runHost: noopHost, onEvent })).resolves.toBeTruthy();

        const res = events.find((e) => e.type === 'tool-result') as Extract<AgentEvent, { type: 'tool-result' }>;
        expect(res.isError).toBe(true);
        expect(String(res.result)).toMatch(/unknown model/i);
        // The loop recovered: it called the model again and finished normally.
        expect(events.some((e) => e.type === 'done')).toBe(true);
        expect(client.calls).toHaveLength(2);
    });

    it('an unknown tool name is caught as an is-error result, not a thrown loop', async () => {
        const client = new ScriptedClient([
            toolResp('tu_x', 'not_a_real_tool', {}),
            textResp('done'),
        ]);
        const { events, onEvent } = recorder();
        await runAgentTurn('do a fake thing', [], { client, runHost: noopHost, onEvent });
        const res = events.find((e) => e.type === 'tool-result') as Extract<AgentEvent, { type: 'tool-result' }>;
        expect(res.isError).toBe(true);
        expect(events.some((e) => e.type === 'done')).toBe(true);
    });

    it('fires the max-iterations cap on a pathological always-tool-calling model', async () => {
        // The scripted client always returns the same tool_use (ScriptedClient repeats the last entry).
        const client = new ScriptedClient([toolResp('tu_loop', 'check_composition', { activePlugins: [] })]);
        const { events, onEvent } = recorder();

        await runAgentTurn('loop forever', [], { client, runHost: noopHost, onEvent, maxIterations: 3 });

        const err = events.find((e) => e.type === 'error') as Extract<AgentEvent, { type: 'error' }>;
        expect(err).toBeTruthy();
        expect(err.message).toMatch(/maximum of 3/);
        // It stopped at the cap — exactly 3 chat calls, not unbounded.
        expect(client.calls).toHaveLength(3);
        expect(events.some((e) => e.type === 'done')).toBe(false);
    });

    it('the default cap constant is a sane bound', () => {
        expect(AGENT_MAX_ITERATIONS).toBeGreaterThan(1);
        expect(AGENT_MAX_ITERATIONS).toBeLessThanOrEqual(100);
    });

    it('an abort stops the loop cleanly (no further chat calls, no error event)', async () => {
        const controller = new AbortController();
        // Abort during the FIRST chat call; the loop should not make a second call.
        const client = new ScriptedClient(
            [
                toolResp('tu_1', 'check_composition', { activePlugins: [] }),
                textResp('should never be reached'),
            ],
            (n) => { if (n === 1) controller.abort(); },
        );
        const { events, onEvent } = recorder();

        await runAgentTurn('start then abort', [], { client, runHost: noopHost, onEvent, signal: controller.signal });

        // Only one chat call happened; the loop broke at the top of the next iteration.
        expect(client.calls).toHaveLength(1);
        expect(events.some((e) => e.type === 'error')).toBe(false);
        expect(events.some((e) => e.type === 'done')).toBe(false);
    });

    it('does not mutate the caller-supplied history array', async () => {
        const client = new ScriptedClient([textResp('ok')]);
        const prior: LlmMessage[] = [{ role: 'user', content: [{ type: 'text', text: 'earlier' }] }];
        const updated = await runAgentTurn('now', prior, { client, runHost: noopHost, onEvent: () => {} });
        expect(prior).toHaveLength(1);                 // untouched
        expect(updated.length).toBeGreaterThan(prior.length);
    });
});
