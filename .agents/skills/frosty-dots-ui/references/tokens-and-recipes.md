# Frosty Dots UI: Tokens & Reference Recipes

## 1. Core `:root` Design Tokens

```css
:root {
    color-scheme: dark;
    interpolate-size: allow-keywords;

    /* Elevation Scale */
    --bg-deep: #050505;
    --bg-panel: #0c0c0c;
    --bg-surface: #151515;
    --bg-surface-hover: #1c1c1c;
    --bg-surface-elevated: #1c1c1c;
    --bg-surface-elevated-hover: #252525;

    /* Mocha Accents */
    --mocha-white: #F8F6FC;
    --mocha-mauve: #C084FC;
    --mocha-lavender: #afa5ff;
    --mocha-lavender-light: #d2d2ff;
    --mocha-lavender-dark: #9688ff;
    --mocha-lavender-obsidian: #231f3e;
    --mocha-teal: #91ffed;
    --mocha-sapphire: #7dd6ff;

    /* Y-O-G-B-P Semantic Palette */
    --color-y: #fff3ba;
    --color-o: #ffe2c6;
    --color-g: #91ffed;
    --color-b: #9ad8ff;
    --color-p: #B5A3FF;
    --miss: #F69597;
    --accent: #B5A3FF;

    /* Foregrounds */
    --primary: #F8F6FC;
    --secondary: #e0e8ff;
    --muted: #9E95B8;
    --dim: #4B4188;

    /* Halftone & Glass Tokens */
    --halftone-cell: 2.5px;
    --canvas-halftone-cell: 2.5px;
    --halftone-contrast: 7;
    --radius-lg: 12px;
    --radius: 10px;
    --radius-sm: 8px;
    --in-oklab: ;

    --glass-blur: blur(28px) saturate(175%) brightness(1.06);
    --glass-blur-sm: blur(16px) saturate(155%) brightness(1.04);
    --glass-rim: #d2d2ff16;
    --glass-highlight: #d2d2ff29;
    --glass-sheen: #d2d2ff11;
}

@supports (background: linear-gradient(in oklab, white, black)) {
    :root {
        --in-oklab: in oklab;
    }
}
```

## 2. 6-Layer Cumulative Progressive Header Blur

```css
header {
    position: fixed;
    top: 0;
    inset-inline: 0;
    z-index: 30;
    overflow: visible;
    padding: 1.15rem max(2%, calc((100% - 1620px) / 2)) 2rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
}

header::before {
    content: '';
    position: absolute;
    inset: 0 0 -24px 0;
    z-index: 1;
    pointer-events: none;
    background:
        radial-gradient(ellipse 38% 85% at 8% 0% var(--in-oklab), color-mix(in oklab, var(--mocha-lavender) 11%, transparent) 0%, transparent 100%),
        linear-gradient(to bottom var(--in-oklab), color-mix(in oklab, var(--bg-deep) 46%, transparent) 0%, color-mix(in oklab, var(--bg-deep) 36%, transparent) 38%, color-mix(in oklab, var(--bg-panel) 22%, transparent) 64%, color-mix(in oklab, var(--bg-panel) 8%, transparent) 84%, transparent 100%);
}

.header-blur { position: absolute; inset: 0 0 -24px 0; z-index: 0; pointer-events: none; }
.header-blur > span { position: absolute; inset: 0; pointer-events: none; }
.header-blur > span:nth-child(1) { backdrop-filter: blur(1px);  mask-image: linear-gradient(to top, transparent 4%,  black 26%); }
.header-blur > span:nth-child(2) { backdrop-filter: blur(2px);  mask-image: linear-gradient(to top, transparent 16%, black 40%); }
.header-blur > span:nth-child(3) { backdrop-filter: blur(4px);  mask-image: linear-gradient(to top, transparent 28%, black 54%); }
.header-blur > span:nth-child(4) { backdrop-filter: blur(8px);  mask-image: linear-gradient(to top, transparent 40%, black 68%); }
.header-blur > span:nth-child(5) { backdrop-filter: blur(12px); mask-image: linear-gradient(to top, transparent 52%, black 80%); }
.header-blur > span:nth-child(6) { backdrop-filter: blur(16px); mask-image: linear-gradient(to top, transparent 64%, black 92%); }
```

## 3. Inverted `5px` Halftone & Water Ripple Recipe

```css
@property --ripple-r { syntax: '<length>'; inherits: true; initial-value: 0px; }
@property --ripple-w { syntax: '<length>'; inherits: true; initial-value: 35px; }
@property --ripple-l { syntax: '<length>'; inherits: true; initial-value: 60px; }

:is(.btn-halftone, .btn-ripple) {
    --halftone-cell: 5px;
    position: absolute;
    inset: 0;
    border-radius: inherit;
    overflow: hidden;
    isolation: isolate;
    pointer-events: none;
    z-index: 0;
    mix-blend-mode: multiply;
}

:is(.btn-halftone, .btn-ripple)::before {
    content: '';
    position: absolute;
    inset: 0;
    background-color: #000;
    background-image:
        radial-gradient(circle closest-side, #fff 0%, #dcdcdc 30%, #646464 64%, #000 92%),
        radial-gradient(circle 50px at var(--btn-x, -9999px) var(--btn-y, -9999px), #fff 0%, #dcdcdc 28%, #b6b6b6 58%, #969696 92%, #969696 100%);
    background-size: var(--halftone-cell) var(--halftone-cell), 100% 100%;
    background-blend-mode: multiply, normal;
    filter: contrast(var(--halftone-contrast)) invert(1);
}

:is(.btn-halftone, .btn-ripple)::after {
    content: '';
    position: absolute;
    inset: 0;
    background: var(--mocha-lavender-obsidian);
    mix-blend-mode: screen;
}
```

## 4. Top-Anchored WebGL2 Expressive Flow (GLSL Fragment Core)

```glsl
vec2 cellIdx = floor(gl_FragCoord.xy / u_cell);
vec2 cellCenter = (cellIdx + 0.5) * u_cell;
vec2 uv = cellCenter / u_res;
float aspect = u_res.x / max(u_res.y, 1.0);

float t = u_time * 0.48;
float x = uv.x * aspect;
float flow = t * 0.34 + 0.10 * sin(t * 0.65);

float warp = fluidNoise(vec2(x * 0.65 - flow * 0.6, t * 0.18));
float swell1 = 0.5 + 0.5 * sin(x * 2.4 - flow * 2.2 + warp * 1.4);
float swell2 = 0.5 + 0.5 * sin(x * 3.9 - flow * 3.1 + 1.7 - warp * 1.1);
float swell3 = 0.5 + 0.5 * sin(x * 1.5 + flow * 1.1 + 3.1);
float waterCrest = 0.48 * swell1 + 0.32 * swell2 + 0.20 * swell3;

float presence = smoothstep(0.0, 1.0, u_presence);
float edgeTaper = smoothstep(0.0, 0.14, uv.x) * smoothstep(1.0, 0.86, uv.x);
float waveHeight = 2.0 * (0.14 + 0.22 * waterCrest + 0.05 * warp) * mix(0.65, 1.0, edgeTaper) * mix(0.25, 1.0, presence);
float topDist = 1.0 - uv.y;
float topMask = pow(1.0 - smoothstep(0.0, max(waveHeight, 0.001), topDist), 1.75) * mix(0.45, 1.0, edgeTaper);
```
