/**
 * AgentPanel — the in-browser EvolMoves assistant chat (Host B increment 3; `doc/archive/
 * evolbrew-agentic-interface.md` §2/§10). It gates on a pasted LLM key (mounting {@link LlmKeyPanel} until
 * one is set), then runs the client-side agent loop ({@link runAgentTurn}) against the user's own compute:
 * one {@link WorkerRunHost} drives the in-browser WASM kernel, and one {@link LlmClient} (built from the
 * pasted key) talks to the provider. The transcript renders every {@link AgentEvent} — assistant text plus
 * COLLAPSIBLE tool-call / tool-result rows — so the user SEES exactly what the agent did.
 *
 * SAFETY (§6/§10): launching a run is the user's own compute (autonomous); there are NO ledger tools, so
 * the agent cannot post to the shared ledger from here. All secret-handling stays in `../agent/llm-key`.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { hasLlmKey, getLlmKey, getLlmProvider } from '../agent/llm-key';
import { LlmKeyPanel } from './LlmKeyPanel';
import { makeLlmClient, type LlmClient, type LlmMessage } from '../agent/llm-client';
import { WorkerRunHost } from '../agent/worker-run-host';
import { runAgentTurn, type AgentEvent } from '../agent/agent-loop';

/** One entry in the rendered transcript: a user's own message, or an emitted agent event. */
type UserItem = { kind: 'user'; text: string };
type TranscriptItem = UserItem | AgentEvent;

/** Pretty-print a tool result / input for the collapsible rows. */
function fmt(value: unknown): string {
    if (typeof value === 'string') return value;
    try { return JSON.stringify(value, null, 2); } catch { return String(value); }
}

/** A collapsible row showing one tool call + (later) its result. */
function ToolRow({ item }: { item: Extract<AgentEvent, { type: 'tool-call' | 'tool-result' }> }) {
    const isResult = item.type === 'tool-result';
    const payload = isResult ? item.result : (item as Extract<AgentEvent, { type: 'tool-call' }>).input;
    const error = isResult && item.isError;
    return (
        <details className={`agent-tool ${isResult ? 'agent-tool-result' : 'agent-tool-call'}`} style={agentToolStyle(error)}>
            <summary style={{ cursor: 'pointer', fontSize: '.72rem' }}>
                <span className="muted">{isResult ? (error ? '⚠ tool error' : '↳ tool result') : '→ tool call'}</span>{' '}
                <code>{item.name}</code>
            </summary>
            <pre style={preStyle}>{fmt(payload)}</pre>
        </details>
    );
}

function agentToolStyle(error: boolean | undefined): React.CSSProperties {
    return {
        margin: '.2rem 0', padding: '.25rem .5rem', borderRadius: 4,
        border: `1px solid ${error ? '#c0392b55' : '#8884'}`,
        background: error ? '#c0392b11' : '#8881',
    };
}

const preStyle: React.CSSProperties = {
    margin: '.3rem 0 0', padding: '.4rem', fontSize: '.68rem', lineHeight: 1.35,
    overflowX: 'auto', whiteSpace: 'pre', background: '#0002', borderRadius: 3, maxHeight: '18rem',
};

const bubbleBase: React.CSSProperties = { margin: '.3rem 0', padding: '.4rem .6rem', borderRadius: 6, fontSize: '.8rem', lineHeight: 1.4, whiteSpace: 'pre-wrap' };

/** Render one transcript item. */
function TranscriptRow({ item }: { item: TranscriptItem }) {
    if ('kind' in item) {
        return <div style={{ ...bubbleBase, background: '#4a90d922', alignSelf: 'flex-end', marginLeft: '2rem' }}><strong className="small muted">you</strong><div>{item.text}</div></div>;
    }
    switch (item.type) {
        case 'assistant-text':
            return <div style={{ ...bubbleBase, background: '#8881', marginRight: '2rem' }}>{item.text}</div>;
        case 'tool-call':
        case 'tool-result':
            return <ToolRow item={item} />;
        case 'done':
            return null;   // natural end — no visible row (the assistant text already showed)
        case 'error':
            return (
                <div className="small idk-err" style={{ ...bubbleBase, background: '#c0392b11' }}>
                    ⚠ {item.message}
                    {/\b401\b/.test(item.message) && <div className="small muted">Check your API key below (Reveal / Replace).</div>}
                </div>
            );
        default:
            return null;
    }
}

export function AgentPanel() {
    // Re-check the key on demand: LlmKeyPanel writes localStorage internally, so bump this to re-gate
    // once the user has saved a key.
    const [gateTick, setGateTick] = useState(0);
    const keyPresent = useMemo(() => hasLlmKey(), [gateTick]);

    const [items, setItems] = useState<TranscriptItem[]>([]);
    const [input, setInput] = useState('');
    const [running, setRunning] = useState(false);

    // One run host + a persistent conversation history for the whole session (host-agnostic loop threads it).
    const hostRef = useRef<WorkerRunHost | null>(null);
    if (hostRef.current === null) hostRef.current = new WorkerRunHost();
    const historyRef = useRef<LlmMessage[]>([]);
    const abortRef = useRef<AbortController | null>(null);
    const scrollRef = useRef<HTMLDivElement | null>(null);

    // Keep the transcript scrolled to the newest message.
    useEffect(() => { scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight }); }, [items]);

    const send = useCallback(async () => {
        const text = input.trim();
        if (text === '' || running) return;
        setInput('');
        setItems((xs) => [...xs, { kind: 'user', text }]);
        setRunning(true);

        const controller = new AbortController();
        abortRef.current = controller;

        let client: LlmClient;
        try {
            client = makeLlmClient(getLlmProvider(), getLlmKey()!);
        } catch (e) {
            setItems((xs) => [...xs, { type: 'error', message: (e as Error).message }]);
            setRunning(false);
            abortRef.current = null;
            return;
        }

        try {
            const updated = await runAgentTurn(text, historyRef.current, {
                client,
                runHost: hostRef.current!,
                signal: controller.signal,
                onEvent: (e) => setItems((xs) => [...xs, e]),
            });
            historyRef.current = updated;
        } catch (e) {
            // runAgentTurn is designed not to throw, but surface anything unexpected rather than swallow it.
            setItems((xs) => [...xs, { type: 'error', message: (e as Error).message ?? String(e) }]);
        } finally {
            setRunning(false);
            abortRef.current = null;
        }
    }, [input, running]);

    const stop = useCallback(() => { abortRef.current?.abort(); setRunning(false); }, []);

    const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
        if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void send(); }
    };

    if (!keyPresent) {
        return (
            <section className="panel">
                <h2>Assistant</h2>
                <div className="panel-body">
                    <p className="small muted" style={{ margin: '.1rem 0 .6rem' }}>
                        The assistant composes, validates, launches, and monitors an EvolMoves analysis for you,
                        using your own LLM-provider API key (it runs in this browser against your own compute).
                        Paste a key to begin.
                    </p>
                    <LlmKeyPanel />
                    <div style={{ marginTop: '.6rem' }}>
                        <button type="button" onClick={() => setGateTick((n) => n + 1)}>I've added my key — start chatting →</button>
                    </div>
                </div>
            </section>
        );
    }

    return (
        <section className="panel">
            <h2>Assistant</h2>
            <div className="panel-body">
                <p className="small muted" style={{ margin: '.1rem 0 .5rem' }}>
                    Ask in plain language — e.g. <em>"set up a Yule tree prior with GTR+Γ on my alignment and run it"</em>.
                    The agent uses only EvolMoves' model catalogue and runs in your browser; it cannot post to any shared ledger.
                </p>

                <div
                    ref={scrollRef}
                    style={{ display: 'flex', flexDirection: 'column', gap: 0, maxHeight: '28rem', overflowY: 'auto', padding: '.25rem', border: '1px solid #8883', borderRadius: 6, background: '#0001' }}
                >
                    {items.length === 0
                        ? <div className="small muted" style={{ padding: '.5rem' }}>No messages yet.</div>
                        : items.map((item, i) => <TranscriptRow key={i} item={item} />)}
                    {running && <div className="small muted" style={{ padding: '.35rem .5rem' }}>thinking…</div>}
                </div>

                <div style={{ display: 'flex', gap: '.4rem', marginTop: '.5rem', alignItems: 'flex-end' }}>
                    <textarea
                        value={input}
                        onChange={(e) => setInput(e.target.value)}
                        onKeyDown={onKeyDown}
                        placeholder="Describe the analysis you want…"
                        rows={2}
                        spellCheck={false}
                        disabled={running}
                        style={{ flex: 1, resize: 'vertical', fontFamily: 'inherit', fontSize: '.8rem', padding: '.35rem .5rem' }}
                    />
                    {running
                        ? <button type="button" className="danger" onClick={stop}>■ Stop</button>
                        : <button type="button" onClick={() => void send()} disabled={input.trim() === ''}>Send</button>}
                </div>
            </div>
        </section>
    );
}
