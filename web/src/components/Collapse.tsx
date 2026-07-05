/**
 * Collapse — a mounted-collapse container for radio sub-option blocks.
 *
 * The children stay MOUNTED whether open or not; CSS (`.collapse` in styles.css) animates
 * `max-height`/`opacity` so that when a sibling radio is selected and this block's sub-params
 * disappear, they contract SMOOTHLY instead of the list jumping (which loses the user's place).
 * `prefers-reduced-motion` disables the transition.
 *
 * Always-mounting is safe: the children are only `OptionField`s bound to `optValues`; mounting one
 * never writes to `optValues` (it writes only on user input), and a non-selected plugin is not in
 * `activePlugins`, so nothing about a collapsed block reaches the emitted manifest.
 *
 * (M6) When CLOSED the block is `inert` + `aria-hidden`, so its inputs leave the tab order and the
 * accessibility tree — a keyboard user never tabs into invisible collapsed fields.  (`inert` is not in
 * React 18's stable prop types, so it is spread via a cast; runtime renders `inert=""` which the
 * browser honours.)
 */
import type { ReactNode, HTMLAttributes } from 'react';

export function Collapse({ open, children }: { open: boolean; children: ReactNode }) {
    const inertProps = open ? {} : ({ inert: '' } as unknown as HTMLAttributes<HTMLDivElement>);
    return (
        <div
            className={'collapse' + (open ? ' open' : ' collapsed')}
            aria-hidden={open ? undefined : true}
            {...inertProps}
        >
            {children}
        </div>
    );
}
