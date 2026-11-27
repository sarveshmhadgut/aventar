---
name: frosty-dots-ui
description: >-
  Replicate the dark frosted-glass, HUD-bracket, and halftone-dot UI design system
  ("Frosty Dots UI"): oklab glass elevation tokens, 6-layer cumulative header blur,
  top-anchored WebGL2 expressive halftone flow, 2.5px background halftones, 5px inverted
  hover/click water-ripple halftones, cqi-scaled metric cards, frosted sliders/badges,
  independent accordions, anchored popovers, and strict MWG + CSP compliance.
---

# Frosty Dots UI Design System

A production-grade dark frosted-glass and halftone-dot design system engineered for AI control consoles, dashboards, and developer tools. Built on `in oklab` color interpolation, CSS custom-property scoping, progressive `backdrop-filter` layering, and GPU-accelerated halftone shaders.

---

## 1. Core Aesthetic & Elevation Hierarchy

| Tier | Token | Hex | Role |
| :--- | :--- | :--- | :--- |
| **Tier 0** | `--bg-deep` | `#050505` | Deep charcoal canvas & inverted hover foreground |
| **Tier 1** | `--bg-panel` | `#0c0c0c` | Frosted glass panel base (`--glass-blur`) |
| **Tier 2** | `--bg-surface` | `#151515` | Cards, inputs, dropzones, headers |
| **Tier 2 Hover** | `--bg-surface-hover` | `#1c1c1c` | Subtle lifted neutral |
| **Tier 3** | `--bg-surface-elevated` | `#1c1c1c` | Elevated controls, pills, tooltips, badges |
| **Tier 3 Hover** | `--bg-surface-elevated-hover` | `#252525` | Elevated hover surface |

### Accent & Semantic Palette

- **UI Chrome & Mocha Accents**:
  - `--mocha-white: #F8F6FC` (rest state for interactive controls, buttons, dropzone, doc badges, config labels/sliders)
  - `--mocha-lavender: #afa5ff` (panel headers, header gradients, 4-corner HUD brackets, unhovered `.panel-halftone`, default button/dropzone hover fill, solid slider fill)
  - `--mocha-lavender-dark: #9688ff` (query textarea accent)
  - `--mocha-lavender-light: #d2d2ff`
  - `--mocha-lavender-obsidian: #231f3e` (dark dot tint for inverted lavender hover/click halftones)
  - `--mocha-mauve: #C084FC`, `--mocha-teal: #91ffed`, `--mocha-sapphire: #7dd6ff`
- **Functional Y-O-G-B-P Semantic Palette**:
  - `[Y]` Ambiguous: `--color-y: #fff3ba`
  - `[O]` Stepper / Reindex: `--color-o: #ffe2c6`
  - `[G]` Hit / Featured Response: `--color-g: #91ffed`
  - `[B]` Web Search / Telemetry: `--color-b: #9ad8ff`
  - `[P]` Brand Accent: `--color-p: #B5A3FF`
  - `[Alert]` Miss / Reset / Delete / Cancel: `--miss: #F69597`
- **Glass & Typography Tokens**:
  - `--glass-blur: blur(28px) saturate(175%) brightness(1.06)` (panels, dialogs)
  - `--glass-blur-sm: blur(16px) saturate(155%) brightness(1.04)` (headers, buttons, inputs, badges, metric cards)
  - `--glass-rim: #d2d2ff16`, `--glass-highlight: #d2d2ff29`, `--glass-sheen: #d2d2ff11`
  - Fonts: `'Space Grotesk'` (headings), `'Outfit'` (body), `'Product Sans' / 'Fira Code'` (mono with `font-variant-numeric: tabular-nums` for metrics/timers/scores)
  - Always interpolate gradients and `color-mix()` **`in oklab`** using the `--in-oklab` `@supports` preamble (never `in oklch` with neutrals, avoiding Chromium's powerless-hue pink tint shift).

---

## 2. Signature Visual Effects

### A. 6-Layer Cumulative Progressive Header Blur

Never use bell-curve (`transparent -> black -> transparent`) masks or stack `saturate()` across blur layers, and never clip `header` with `overflow: hidden` (which creates a hard horizontal cut line).

1. Set `header` to `position: fixed; top: 0; inset-inline: 0; overflow: visible; align-items: center;`.
2. Extend both `header::before` (idle radial lavender tint + smooth `in oklab` scrim) and `.header-blur` `24px` past the bottom edge (`inset: 0 0 -24px 0;`).
3. Stack 6 `<span>` elements inside `.header-blur`, each with monotonic `linear-gradient(to top, transparent A%, black B%)` masks (no `-webkit-mask-image`, per Baseline Widely Available):
   - `1px` (`4% -> 26%`), `2px` (`16% -> 40%`), `4px` (`28% -> 54%`), `8px` (`40% -> 68%`), `12px` (`52% -> 80%`), `16px` (`64% -> 92%`).
4. **State-Aware Status Dot**: `.system-status::before` is steady `--accent` when idle, and shifts to `--color-o` with `pulse 1.2s infinite` via `body:has(#status-stepper:not(.is-hidden))`.

### B. Top-Anchored WebGL2 Expressive Halftone Flow

- Fixed full-viewport `#gemini-halftone-canvas` (`z-index: 0`, `mix-blend-mode: screen`), fading in (`opacity: 0 -> 0.92`) via `body:has(#status-stepper:not(.is-hidden)) .canvas-halftone` so it refracts behind the frosted `header`.
- Quantizes fragment coordinates to `--canvas-halftone-cell` (`2.5px`), anchors waves to the top edge (`float topDist = 1.0 - uv.y;`), doubles `waveHeight` (`2.0 * (0.14 + 0.22 * waterCrest + 0.05 * warp)`), and cycles a 5-stop Gemini palette (`Blue -> Violet -> Coral -> Amber -> Cyan`).

### C. 4-Corner Dynamic HUD Brackets & Panel Halftone (`2.5px`)

- `.panel` + `.panel-inner` draw 4 corner `2px` brackets (`10px` -> `18px` on `:hover`) tinted with `--mocha-lavender` (`48%` rest / `72%` hover) and `drop-shadow`.
- `.accordion-section` + `.accordion-section-inner` use `7px` -> `13px` brackets (`1.5px`).
- `.panel-halftone` renders a `2.5px` (`--halftone-cell: 2.5px`) dot-matrix background (`contrast(7)`, `mix-blend-mode: screen`, `opacity: 0.38`) tinted via `::after` (`--mocha-lavender`).
- **Wide-Panel Symmetry Rule**: Never use percentage radial-gradient radii (`60% 60%`) on wide `1fr` panels (it stretches horizontally). Override wide panels like `.panel--query .panel-inner` with fixed pixel radii (`ellipse 205px 240px` rest, `ellipse 170px 195px` hover).

### D. Inverted `5px` Hover & Click Halftones (`.btn-halftone` & `.btn-ripple`)

- `.btn-halftone` and `.btn-ripple` set `--halftone-cell: 5px;` (background stays `2.5px`).
- `@property --ripple-r`, `--ripple-w`, `--ripple-l` animate a concentric halftone water-ripple wave (`2400ms linear`) from pointer coordinates (`--btn-x`, `--btn-y`, `--ripple-x`, `--ripple-y`).
- **Inverted Polarity (Dark Dots on Bright Accent Fill)**:
  - Rest: Tier 3 glass (`border: 1px solid color-mix(in oklab, var(--glass-rim) 115%, rgba(255, 255, 255, 0.04))`, `box-shadow: 0 4px 14px rgba(0, 0, 0, 0.38), inset 0 1px 0 var(--glass-highlight)`, `background: color-mix(in oklab, var(--panel-accent) 10%, color-mix(in oklab, var(--bg-deep) 68%, transparent))`, `color: var(--mocha-white)`).
  - Hover / Ripple / Active (`:not(:disabled, .is-hover-suppressed)`):
    - Container fill becomes `color-mix(in oklab, var(--panel-accent-hover) 92%, var(--bg-panel))` with `160deg` top sheen; text/icon flips to `var(--bg-deep)` (`≥ 4.5:1` WCAG contrast).
    - `:is(.btn-halftone, .btn-ripple)` switches to `mix-blend-mode: multiply` (`opacity: 0.68` on hover), `::before` adds `invert(1)` after `contrast(7)`, and `::after` tints dots via `mix-blend-mode: screen` (`var(--mocha-lavender-obsidian)` for lavender, `color-mix(in oklab, var(--miss) 16%, var(--bg-deep))` for danger/reset/cancel/delete, `color-mix(in oklab, var(--color-o) 16%, var(--bg-deep))` for reindex).
- **Per-Control Accent Map**:
  - Primary / Secondary / Expand buttons: `--mocha-white` → `--mocha-lavender`
  - Reset, Cancel, Doc-Badge Delete: `--mocha-white` / `--miss` → `--miss` (`.doc-badge` fades `.doc-name` out and reveals centered `.doc-badge-actions` / `.doc-del-btn` bin icon via `.doc-badge > .doc-badge-actions { position: absolute; inset: 0; z-index: 2; }`)
  - Reindex: `--mocha-white` → `--color-o`
  - Dropzone: `--mocha-white` rest → `--mocha-lavender` hover + inverted dark `.upload-crosshair` (`rotate(90deg) scale(1.15)`)
  - Query Textarea (`.query-input-wrap`): matches `.upload-dropzone` rest background (`10%` `--mocha-white` over `60%` `--bg-deep`), **no** halftone spans or ripple listeners.

---

## 3. Component Patterns

- **Accented Glass Metric Cards (`.metric-card`)**:
  - `container-type: inline-size` with `clamp()` + `cqi` padding/gap/typography (`max <= 2.5 * min` for WCAG 1.4.4 200% zoom).
  - Uniform `90deg` horizontal `in oklab` background gradient (`8%` accent -> `24%` `--panel-bg`, `14%` on hover), `border-left: 2px solid var(--panel-accent)`, and masked `1px` `90deg` `::before` bevel (`mask-composite: exclude`).
- **Frosted Telemetry Badges (`.badge`)**:
  - Parameterized via `--badge-accent` (`9%` accent on `44%` `--bg-surface`, `var(--glass-blur-sm)`, `1px solid` `18%` tinted rim, `inset 0 1px 0 var(--glass-highlight)`).
- **Solid Glass Sliders (`input[type=range]`)**:
  - Translucent dark glass track groove (`1px` `--glass-rim` + recessed shadow), solid `--mocha-lavender` scorebar fill (`0% -> var(--slider-progress)`), and `--mocha-white` (`--mocha-lavender` hover) frosted orb thumb.
- **Independent Accordions (`.accordion-section`)**:
  - Decouple header and panel hover: never change `.accordion-section-inner` on `:hover`. Style `.accordion-trigger:hover::before` (with inverted halftone + `currentColor` glyphs) independently from `.accordion-panel:hover`.
  - Smooth expand/collapse via `block-size: 0 -> auto`, `@starting-style`, `content-visibility: hidden`, and `hidden="until-found"`.
- **Anchored Confirmation Popover (`.confirm-popover`)**:
  - Native `popover="auto"` anchored via `position-anchor: --confirm-anchor` / `position-area: block-end span-inline-end` with `@starting-style` entry, `.dialog-inner` matching `.panel-inner`, `.dialog-header` matching `.panel-header`, and Tier 3 inverted dialog buttons.

---

## 4. Accessibility, Security & Implementation Checklist

1. **Forced Colors (`@media (forced-colors: active)`)**: Add `1px solid CanvasText` borders to panels, cards, badges, inputs, buttons, `.confirm-popover`; hide `.canvas-halftone`, `.panel-halftone`, `.btn-halftone`, and `.metric-card::before`.
2. **Reduced Motion (`@media (prefers-reduced-motion: reduce)`)**: Disable pulse/spinner/ripple animations and collapse transition durations to `0.01ms`.
3. **CSP & Sanitization**: Load external scripts with SRI + per-request CSP `nonce`, keep zero inline `style=` attributes (`style-src 'self'`), and sanitize rendered Markdown with native `Element.prototype.setHTML` + DOMPurify fallback.

For copy-pasteable CSS tokens, keyframes, header blur layers, and the WebGL2 shader, see [references/tokens-and-recipes.md](./references/tokens-and-recipes.md).
