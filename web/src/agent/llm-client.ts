/**
 * llm-client — a provider-abstracted browser LLM client that talks to the LLM provider DIRECTLY from
 * the browser (Host B, the in-browser agent; `doc/archive/evolbrew-agentic-interface.md` §10). The pasted
 * key (`./llm-key`) lives client-side and is sent ONLY to the provider endpoint — the same trust model
 * as the contributor key.
 *
 * SCOPE: this module ONLY talks to the LLM and returns tool-use *requests*. It does NOT execute tools,
 * dispatch `callAgentTool`, or run the agent loop — that loop (which drives `WorkerRunHost` +
 * `callAgentTool`) is increment 3. Here the client advertises the {@link AgentToolDescriptor} set to the
 * model and parses the model's `tool_use` blocks into a plain {@link LlmResponse}.
 *
 * The concrete {@link AnthropicClient} uses raw `fetch` (not the Anthropic SDK) because this runs in the
 * browser and calls `api.anthropic.com` directly with the `anthropic-dangerous-direct-browser-access`
 * header — the provider's CORS gate for a client-side key. The `fetch` implementation is injectable so
 * tests mock it with no network.
 */

import type { AgentToolDescriptor } from '../../../ts/agent/tools';
import type { LlmProvider } from './llm-key';

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Content blocks + message shapes (provider-neutral; they map 1:1 onto Anthropic's message content)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/** A plain text block. */
export interface TextBlock { type: 'text'; text: string }

/** A model request to call a tool (id + name + parsed input). */
export interface ToolUseBlock { type: 'tool_use'; id: string; name: string; input: unknown }

/** The result of executing a tool, fed back to the model on the next turn (the agent loop, increment 3,
 *  builds these; the client just serializes them). `content` is the tool's textual output. */
export interface ToolResultBlock { type: 'tool_result'; tool_use_id: string; content: string; is_error?: boolean }

/** One content block in a message: text, a tool-use request, or a tool result. */
export type LlmContentBlock = TextBlock | ToolUseBlock | ToolResultBlock;

/** One conversation message. `content` is an array of blocks (matching Anthropic's block model). */
export interface LlmMessage { role: 'user' | 'assistant'; content: LlmContentBlock[] }

/** The parsed result of one `chat` turn: concatenated assistant text, the tool-use requests the model
 *  emitted (to be executed by the loop), and the provider's stop reason. */
export interface LlmResponse {
    /** Concatenated text from all `text` blocks (undefined when the turn is pure tool-use). */
    text?: string;
    /** The tool-call requests the model emitted this turn (empty when it produced only text). */
    toolUses: { id: string; name: string; input: unknown }[];
    /** The provider's stop reason (e.g. `end_turn` / `tool_use` / `max_tokens`). */
    stopReason: string;
}

/** Options for one `chat` turn. */
export interface LlmChatOpts {
    /** An optional system prompt. */
    system?: string;
    /** An AbortSignal to cancel the in-flight request. */
    signal?: AbortSignal;
}

/** The provider-agnostic client interface. A concrete client talks to ONE provider's endpoint. */
export interface LlmClient {
    /** The provider this client targets (e.g. `'anthropic'`). */
    readonly provider: string;
    /**
     * Run one chat turn: send `messages` + advertise `tools` to the model, return its {@link LlmResponse}
     * (text + tool-use requests + stop reason). Does NOT execute tools. Throws a clear error on an HTTP
     * failure (401/429/…) WITHOUT leaking the key.
     */
    chat(messages: LlmMessage[], tools: AgentToolDescriptor[], opts?: LlmChatOpts): Promise<LlmResponse>;
}

/** The `fetch` shape the client depends on (the global `fetch` satisfies it; a test injects a mock). */
export type FetchImpl = (input: string, init: RequestInit) => Promise<Response>;

// ─────────────────────────────────────────────────────────────────────────────────────────────
// AnthropicClient
// ─────────────────────────────────────────────────────────────────────────────────────────────

/** The Anthropic Messages API endpoint. */
export const ANTHROPIC_MESSAGES_URL = 'https://api.anthropic.com/v1/messages';

/** The Anthropic API version header value (pinned; the current stable version string). */
export const ANTHROPIC_VERSION = '2023-06-01';

/** The default model — Anthropic's most capable Opus-tier model (see the claude-api guidance). */
export const DEFAULT_ANTHROPIC_MODEL = 'claude-opus-4-8';

/** The default output-token ceiling for one turn. */
export const DEFAULT_MAX_TOKENS = 4096;

/** Options for constructing an {@link AnthropicClient}. */
export interface AnthropicClientOpts {
    /** Model id (defaults to {@link DEFAULT_ANTHROPIC_MODEL}). */
    model?: string;
    /** Per-turn output-token cap (defaults to {@link DEFAULT_MAX_TOKENS}). */
    maxTokens?: number;
    /** Injectable fetch (defaults to the global `fetch`); a test passes a mock so no network is used. */
    fetchImpl?: FetchImpl;
}

/** One Anthropic response content block (the subset we parse). */
interface AnthropicRespBlock {
    type: string;
    text?: string;
    id?: string;
    name?: string;
    input?: unknown;
}

/** The Anthropic Messages response envelope (the fields we read). */
interface AnthropicResponse {
    content?: AnthropicRespBlock[];
    stop_reason?: string | null;
}

/**
 * A browser {@link LlmClient} for Anthropic. POSTs to {@link ANTHROPIC_MESSAGES_URL} with the pasted key
 * on `x-api-key` + the `anthropic-dangerous-direct-browser-access` header (the CORS gate for a
 * client-side key). Maps {@link AgentToolDescriptor}s → Anthropic's `tools` (`{name, description,
 * input_schema}`) and parses the response `content` blocks into an {@link LlmResponse}. The key is never
 * logged and never leaves this request.
 */
export class AnthropicClient implements LlmClient {
    readonly provider = 'anthropic';
    private readonly key: string;
    private readonly model: string;
    private readonly maxTokens: number;
    private readonly fetchImpl: FetchImpl;

    constructor(key: string, opts: AnthropicClientOpts = {}) {
        if (!key || key.trim() === '') throw new Error('AnthropicClient: an API key is required.');
        this.key = key;
        this.model = opts.model ?? DEFAULT_ANTHROPIC_MODEL;
        this.maxTokens = opts.maxTokens ?? DEFAULT_MAX_TOKENS;
        // Bind so a bare global `fetch` keeps its correct `this` when called through the field.
        const f = opts.fetchImpl ?? (globalThis.fetch as FetchImpl | undefined);
        if (!f) throw new Error('AnthropicClient: no fetch implementation available (pass fetchImpl).');
        this.fetchImpl = opts.fetchImpl ? opts.fetchImpl : (f.bind(globalThis) as FetchImpl);
    }

    async chat(messages: LlmMessage[], tools: AgentToolDescriptor[], opts: LlmChatOpts = {}): Promise<LlmResponse> {
        const body: Record<string, unknown> = {
            model: this.model,
            max_tokens: this.maxTokens,
            messages: messages.map((m) => ({ role: m.role, content: m.content })),
            tools: tools.map(toAnthropicTool),
        };
        if (opts.system) body.system = opts.system;

        let resp: Response;
        try {
            resp = await this.fetchImpl(ANTHROPIC_MESSAGES_URL, {
                method: 'POST',
                headers: {
                    'x-api-key': this.key,
                    'anthropic-version': ANTHROPIC_VERSION,
                    'anthropic-dangerous-direct-browser-access': 'true',
                    'content-type': 'application/json',
                },
                body: JSON.stringify(body),
                signal: opts.signal,
            });
        } catch (e) {
            // Network / abort failure — surface without the key. An abort re-throws as-is so callers
            // can distinguish cancellation from a genuine transport error.
            if ((e as { name?: string }).name === 'AbortError') throw e;
            throw new Error(`Anthropic request failed (network error): ${(e as Error).message}`);
        }

        if (!resp.ok) throw await anthropicHttpError(resp);

        const data = (await resp.json()) as AnthropicResponse;
        return parseAnthropicResponse(data);
    }
}

/** Map an {@link AgentToolDescriptor} to Anthropic's tool shape (`inputSchema` → `input_schema`). */
function toAnthropicTool(t: AgentToolDescriptor): { name: string; description: string; input_schema: unknown } {
    return { name: t.name, description: t.description, input_schema: t.inputSchema };
}

/** Parse Anthropic response `content` blocks into an {@link LlmResponse}. */
function parseAnthropicResponse(data: AnthropicResponse): LlmResponse {
    const textParts: string[] = [];
    const toolUses: { id: string; name: string; input: unknown }[] = [];
    for (const block of data.content ?? []) {
        if (block.type === 'text' && typeof block.text === 'string') {
            textParts.push(block.text);
        } else if (block.type === 'tool_use') {
            toolUses.push({ id: block.id ?? '', name: block.name ?? '', input: block.input ?? {} });
        }
    }
    const out: LlmResponse = { toolUses, stopReason: data.stop_reason ?? 'end_turn' };
    if (textParts.length > 0) out.text = textParts.join('');
    return out;
}

/**
 * Build a clear Error from a non-2xx Anthropic response WITHOUT leaking the key. Reads the provider's
 * error `message` when present (that body never echoes the key), else a generic status line. Common
 * statuses get a friendlier hint (401 = bad/missing key, 429 = rate limited).
 */
async function anthropicHttpError(resp: Response): Promise<Error> {
    let providerMessage = '';
    try {
        const body = (await resp.json()) as { error?: { message?: string } };
        providerMessage = body?.error?.message ?? '';
    } catch { /* non-JSON error body — ignore */ }

    let hint = '';
    if (resp.status === 401) hint = ' — check that your API key is correct and active';
    else if (resp.status === 403) hint = ' — your API key lacks permission for this request';
    else if (resp.status === 429) hint = ' — rate limited; wait and retry';
    else if (resp.status >= 500) hint = ' — the provider had a server error; retry shortly';

    const detail = providerMessage ? `: ${providerMessage}` : '';
    return new Error(`Anthropic API error (HTTP ${resp.status})${hint}${detail}`);
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Factory
// ─────────────────────────────────────────────────────────────────────────────────────────────

/** Extra construction options threaded through {@link makeLlmClient} (e.g. an injected fetch for tests). */
export interface MakeLlmClientOpts extends AnthropicClientOpts {}

/**
 * Build an {@link LlmClient} for `provider` with the pasted `key`. Only `anthropic` is implemented in
 * v1; any other provider throws a clear "not yet supported" error — structured so OpenAI (etc.) slots in
 * later as another `case`. The `key` is passed straight to the client and never logged.
 */
export function makeLlmClient(provider: LlmProvider, key: string, opts: MakeLlmClientOpts = {}): LlmClient {
    switch (provider) {
        case 'anthropic':
            return new AnthropicClient(key, opts);
        case 'openai':
            throw new Error("LLM provider 'openai' is not yet supported (only 'anthropic' is available).");
        default:
            throw new Error(`LLM provider '${provider as string}' is not yet supported (only 'anthropic' is available).`);
    }
}
