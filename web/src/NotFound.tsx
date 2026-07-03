/**
 * A "fail-whale" 404 page built from the procedural spooky-cauldron scene (`spookyCauldron.ts`):
 * a gnarled tree behind a green-mouthed cauldron flanked by a witch + wizard, critters raining in.
 * A fresh random seed per load, so the tree + arrangement differ each visit.
 */
import { useState } from 'react';
import { makeSpookyCauldronSVG } from './spookyCauldron';

export function NotFound() {
    const [svg] = useState(() =>
        makeSpookyCauldronSVG({
            seed: Math.floor(Math.random() * 1e9),
            palette: {
                ink: '#1d1d1f',       // near-black silhouettes on the light page
                paper: null,          // transparent — sit on the app canvas
                opening: '#25c274',   // the potion-green cauldron mouth
                detail: '#f5f5f7',    // light cut-outs (eyes, hat stars) inside the dark shapes
            },
        }),
    );
    return (
        <div className="notfound">
            <div className="nf-scene" dangerouslySetInnerHTML={{ __html: svg }} />
            <div className="nf-code">404</div>
            <p className="nf-msg">This brew went cold — there's nothing bubbling at this address.</p>
            <a className="nf-home" href={import.meta.env.BASE_URL}>← Back to the cauldron</a>
        </div>
    );
}
