# Plan: Exercise Selection Screen — Gym Form Coach

## Context

The project is a blank React + Vite + Tailwind CSS v4 app with the AstraUI kit (`@figma/astraui` v1.0.0) installed. The user wants an exercise-selection screen for a gym-form coaching app with a dark aesthetic, custom coach tokens (--coach-green, --coach-amber), AstraUI SidebarNavigation, selectable exercise cards, and a kit Button to start.

The user states they have updated their design system CSS — but those files do not exist yet. The plan creates them as part of this implementation.

## Kit Findings

| Component | Available? | Notes |
|---|---|---|
| `SidebarNavigation` | ✅ Yes | 60px icon rail, required on every desktop page |
| `SidebarButton` | ✅ Yes | Children of SidebarNavigation |
| `Button` | ✅ Yes | `variant="primary"` pill button |
| `ThemeProvider` | ✅ Yes | Manages dark mode via `.dark` on `<html>` |
| `Card` / `ListItem` | ❌ No | Not in catalog — use `<div>` with kit surface tokens + justification comment |
| `ItemCard` | ✅ Yes (exists) | For video/media thumbnails — does NOT fit selectable-exercise pattern |

## Approach

### 1. CSS — Define Coach Design System Tokens

**File: `src/index.css`**

Add before `@import 'tailwindcss'`:
```css
@import '@figma/astraui/styles.css';
```

Define CSS custom properties in `:root` for the coach design system. These are the tokens the user wants generated UI to consume:
- `--coach-green: #00E676` — selection highlight, active states, Start button accent
- `--coach-amber: #FFB300` — secondary accent (badges, descriptors)
- `--coach-bg: #0f1117` — dark page background (overrides brand-tertiary in dark mode)
- `--coach-surface: #1a1d27` — card surface in dark context
- `--coach-surface-hover: #222536` — card hover state
- `--coach-border: rgba(255,255,255,0.08)` — default card border
- `--coach-border-selected: var(--coach-green)` — selected card border
- Font family tokens to wire Instrument Sans from AstraUI

### 2. App.tsx — Full Screen Implementation

**Wrap root in `ThemeProvider` forced to dark mode** using `setTheme('dark')` in a useEffect, so all AstraUI tokens flip to their dark variants.

**Layout**: `flex h-screen` — `SidebarNavigation` (60px) + `<main>` (flex-1).

**SidebarNavigation children**:
- `SidebarButton` with `Dumbbell` icon (active — exercises screen)
- `SidebarButton` with `BarChart2` icon
- `SidebarButton` with `User` icon
- Footer: `SidebarButton` with `Settings` icon + `Avatar`

**Main content area**:
- `bg-[var(--coach-bg)]` full height — dark canvas
- Top section: screen title ("Select Exercise") + subtitle descriptor
- Exercise grid: `grid grid-cols-2 gap-xl` (scalable, accommodates more cards as library grows)
- Bottom bar: `Button variant="primary"` disabled until selection made

### 3. Exercise Cards — Plain `<div>` with Kit Tokens

Since AstraUI has no `Card` or `ListItem` component, exercise cards are `<div>` elements. Justification comment required by kit rules.

Each card:
```tsx
{/* using <div> instead of kit Card: AstraUI has no Card or ListItem component in catalog */}
<div
  className="rounded-corner-lg p-xl flex flex-col gap-md cursor-pointer transition-all"
  style={{
    background: 'var(--coach-surface)',
    border: `1px solid ${selected ? 'var(--coach-green)' : 'var(--coach-border)'}`,
  }}
  onClick={() => setSelected(exercise.id)}
>
  <div className="text-title">  {/* kit type token */}
    {/* thin-line icon (lucide, size={32}) */}
  </div>
  <span className="text-label">{exercise.name}</span>
  <span className="text-label-sm text-text-secondary">{exercise.descriptor}</span>
</div>
```

Selection state: `border-[var(--coach-green)]` — green border, no glow/neon per brief.

### 4. Start Button

```tsx
{/* Kit Button — primary variant; disabled until exercise selected */}
<Button variant="primary" disabled={!selectedId} onClick={handleStart}>
  Start Session
</Button>
```

Note: AstraUI `Button` uses `brand-primary` (#5250f3 purple) for `variant="primary"`. To render `--coach-green` instead, wrap the Button in a `<div style={{ '--brand-primary': 'var(--coach-green)' }}>` — this cascades into AstraUI's compiled styles and produces #00E676. This is the identical pattern already verified on the set-summary screen.

### 5. Exercise Data

Exactly two real exercises the engine supports, plus one non-interactive placeholder:
```ts
const exercises = [
  { id: 'bicep-curl', name: 'Bicep Curl', icon: Zap, descriptor: 'Upper body · Unilateral' },
  { id: 'squat', name: 'Squat', icon: ArrowDown, descriptor: 'Lower body · Bilateral' },
]
// Plus one visually distinct placeholder card rendered at reduced opacity (opacity-30),
// non-interactive (pointer-events-none), with label "More coming soon" and no icon action.
```

Icons from `lucide-react` (thin line weight `strokeWidth={1.5}`, `size={32}`).

## Files to Create / Modify

| File | Action |
|---|---|
| `src/index.css` | Add AstraUI import, define `--coach-*` tokens, Instrument Sans wiring |
| `src/App.tsx` | Full exercise selection screen implementation |

## Verification

1. Preview renders dark canvas with 60px sidebar on the left
2. Sidebar buttons are kit `SidebarButton` components
3. Exercise cards show in a 2-column grid with exercise name, thin-line icon, and descriptor
4. Clicking a card highlights it with `--coach-green` border (no glow)
5. "Start Session" button is disabled (muted) until a card is selected, then becomes active
6. No raw hex values in JSX — only CSS variable references
7. `ThemeProvider` wraps the app root
8. Build passes: `pnpm run build`
