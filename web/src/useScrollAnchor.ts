import { useEffect, useLayoutEffect, useRef } from 'react';

/**
 * Manual scroll anchoring — keep the just-interacted control fixed in the viewport across a reflow.
 *
 * Toggling a control (e.g. "Sample the indel parameters") can mutate a panel ABOVE it in the same column
 * (the "Selected model" summary gains a line and grows); everything below then shifts down while the scroll
 * position stays put, so the control the user just clicked jumps out from under the cursor.  The browser's
 * own scroll anchoring (`overflow-anchor`) is unreliable around click/focus, so we do it by hand:
 *   1. on pointerdown (capture phase, BEFORE React's onChange fires + reflows) record the interacted
 *      element's viewport top;
 *   2. after the resulting commit, measure its new top and `scrollBy` the delta — pinning it in place.
 * One document-level listener, so it fixes EVERY panel-pushes-a-control case, not just the indel one.
 */
export function useScrollAnchor(): void {
    const pending = useRef<{ el: Element; top: number } | null>(null);

    useEffect(() => {
        const onPointerDown = (e: PointerEvent) => {
            const t = e.target;
            if (!(t instanceof Element)) return;
            // Anchor to the clicked control's row (a label/button), else the element itself.
            const el = t.closest('label, button, [role="button"]') ?? t;
            pending.current = { el, top: el.getBoundingClientRect().top };
        };
        // Capture phase: read the position before React re-renders and the layout shifts.
        document.addEventListener('pointerdown', onPointerDown, true);
        return () => document.removeEventListener('pointerdown', onPointerDown, true);
    }, []);

    // Runs after every commit; if a pointerdown is pending, restore that element's viewport position once.
    useLayoutEffect(() => {
        const a = pending.current;
        pending.current = null;
        if (!a || !a.el.isConnected) return;
        const delta = a.el.getBoundingClientRect().top - a.top;
        if (Math.abs(delta) > 1) window.scrollBy(0, delta);
    });
}
