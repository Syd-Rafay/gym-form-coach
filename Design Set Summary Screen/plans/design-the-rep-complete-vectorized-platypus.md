# Plan: Rep Complete / Set Summary Screen

## Context

The gym-form-coach app is currently a blank React + Vite + Tailwind v4 shell with no screens implemented. The user wants the "Rep Complete / Set Summary" screen — a modal/card that appears over a frozen, dimmed camera feed after a set is finished, displaying rep count, quality breakdown, duration, and two action buttons.

AstraUI kit (`@figma/astraui` 1.0.0) is already installed. The user's design system CSS variables (`--coach-green`, `--coach-amber`, etc.) need to be defined since `src/index.css` currently only contains `@import 'tailwindcss'`.

## Modal vs. Custom Overlay: Decision

**AstraUI `Modal` is not suitable** for this specific layout. Its built-in `modal-scrim` backdrop renders as a solid overlay color — it cannot surface a camera-feed background behind the card. The visual intent (card floating over a dimmed, frozen workout frame) requires the camera background to be visible through the overlay.

**Ruling:** Use a custom full-screen overlay container with AstraUI tokens for colors/surfaces, and AstraUI `Button` / `ButtonGroup` for actions. Note this justification inline per kit-first stop rules.

## What Changes

### 0. Note on `/styles/global.css`

The user references `/styles/global.css` as already updated with their design system. That file does not exist in the repo — `src/index.css` is the only CSS file. The `--coach-*` tokens will be defined there. If the user has a global.css elsewhere, it should be imported from `src/index.css`.

### 1. `src/index.css` — Wire AstraUI + define design system tokens

Add the AstraUI stylesheet import and define the `--coach-*` custom properties the user's design system specifies:

```css
@import '@figma/astraui/styles.css';
@import 'tailwindcss';

:root {
  --coach-green: #00E676;
  --coach-amber: #FFB300;
  --coach-red: #FF5252;
  --coach-bg: #090909;
  --coach-surface: rgba(18, 18, 18, 0.92);
  --coach-surface-elevated: rgba(28, 28, 28, 0.96);
  --coach-rep-display-size: 68px;
  --coach-rep-display-weight: 700;
  --coach-font: 'Instrument Sans', system-ui, sans-serif;
}
```

`@import '@figma/astraui/styles.css'` must come before `@import 'tailwindcss'`.

### 2. `src/App.tsx` — Add ThemeProvider + render the screen

Wrap with `ThemeProvider` (required for dark mode) and render `SetSummaryScreen` with mock props:

```tsx
import { ThemeProvider } from '@figma/astraui'
import '@figma/astraui/styles.css'  // (also in index.css — belt-and-suspenders for kit wiring)
import SetSummaryScreen from './components/SetSummaryScreen'

export default function App() {
  return (
    <ThemeProvider>
      <SetSummaryScreen
        repsDone={10}
        repsTarget={10}
        goodReps={8}
        flawedReps={2}
        durationSeconds={59.7}
        onContinue={() => {}}
        onEndSession={() => {}}
      />
    </ThemeProvider>
  )
}
```

### 3. `src/components/SetSummaryScreen.tsx` — New component

Structure:
- **Root**: `min-h-screen` full-screen container with `--coach-bg` background + subtle radial gradient to simulate a frozen dark camera frame. Uses AstraUI token `bg-surface-dark` as a fallback layer for the dimmed feed illusion.
- **Overlay card**: Centered absolutely/flexed, uses `--coach-surface-elevated` background, `rounded-2xl`, `p-xl` spacing (AstraUI `gap-xl`, `p-xl` spacing tokens). NOT an AstraUI `<Modal>` (justified above — Modal scrim blocks camera-feed background).
- **Headline**: `"SET COMPLETE"` — AstraUI `text-caption` class (uppercase semibold), `text-text-secondary` color. Subtle, not shouty.
- **Rep count**: `"10 / 10"` — CSS variable `--coach-rep-display-size` (68px), `font-semibold`, `text-text-primary`. This exceeds AstraUI's max type scale (`text-title` = 24px); justified as a sport-display numeral pattern outside the kit's UI-text scale. Style via inline `style={{ fontSize: 'var(--coach-rep-display-size)', fontWeight: 'var(--coach-rep-display-weight)', fontFamily: 'var(--coach-font)' }}`.
- **Rep quality row**: Two pill badges:
  - `GOOD 8` — `background: var(--coach-green)`, dark text, `rounded-full px-md py-xs text-label-sm font-semibold`
  - `FLAWED 2` — `background: var(--coach-amber)`, dark text, same shape
  - Styled via inline vars (not AstraUI status tokens `bg-success`/`bg-warning` which resolve to kit colors, not `--coach-*`)
- **Duration**: `"59.7s"` — `text-label text-text-secondary`
- **Actions** (AstraUI `ButtonGroup` with `align="stack"` for mobile-first layout):
  - `<Button variant="primary">Continue</Button>` — AstraUI primary (purple by default; override with `className` and CSS to use `--coach-green` via `style`)
  - `<Button variant="neutral">End Session</Button>` — AstraUI neutral, naturally muted

**Continue button color override — verified mechanism:**

Inspected `node_modules/@figma/astraui/dist/styles.css` directly. `variant="primary"` applies the Tailwind class `bg-brand-primary`, which compiles to `background-color: var(--brand-primary)`. The hover state uses `bg-brand-secondary` → `background-color: var(--brand-secondary)`. Both are CSS custom properties, not hardcoded hex.

**Chosen method:** Wrap the Continue `<Button>` in a `<div style={{ '--brand-primary': 'var(--coach-green)', '--brand-secondary': '#00c853' }}>`. CSS custom properties cascade — the nearest ancestor value wins. An inline style has higher specificity than any stylesheet rule, so this override is guaranteed to work regardless of import order. No fragile className hacking, no fighting specificity.

```tsx
<div style={{ '--brand-primary': 'var(--coach-green)', '--brand-secondary': '#00c853' } as React.CSSProperties}>
  <Button variant="primary">Continue</Button>
</div>
```

## File Summary

| File | Action |
|---|---|
| `src/index.css` | Add AstraUI import + define `--coach-*` variables |
| `src/App.tsx` | Add `ThemeProvider`, render `SetSummaryScreen` |
| `src/components/SetSummaryScreen.tsx` | New component (create directory) |

## Verification

1. Dev server hot-reloads and shows the summary card centered over a dark background
2. "SET COMPLETE" label, "10 / 10" large numerals, two pill badges (green/amber), duration, and two buttons all visible
3. No browser console errors about missing imports
4. AstraUI dark mode active (card surfaces are dark, text is white/light)
5. Buttons are functional (onClick handlers fire)
