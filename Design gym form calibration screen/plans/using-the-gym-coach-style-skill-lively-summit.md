# Plan: Gym Form Coach — Camera Calibration Screen

## Context

This is the "before-workout" setup/calibration screen for gym-form-coach. It guides the user into correct camera framing before a workout begins — a calm, instructional precursor to the active HUD screen. The screen is immersive: camera feed dominates ~90% of the viewport, with thin overlay lines, a body-silhouette guide, reactive status text, a progress ring, and a dismissible tip card. Visual language: dark, restrained, green = aligned / amber = adjusting.

The project is a blank React + Vite + Tailwind v4 scaffold with the **AstraUI kit** (`@figma/astraui`) installed. The kit governs all component and token choices.

## Notes on user's design system

The user mentioned a `src/styles/global.css` file with custom CSS variables — but no such file exists in the repo yet. `src/index.css` only contains `@import 'tailwindcss';`. I will:
1. Create `src/styles/global.css` with the calibration screen's custom CSS variables (green/amber states, overlay colors, progress ring color) as CSS custom properties scoped to the screen.
2. Import it from `src/index.css` after the AstraUI styles import.
3. Use `var(--...)` in JSX class names and inline style overrides where the kit has no answer.

## Implementation approach

### File changes

**`src/index.css`** — add AstraUI styles import and new global.css import:
```css
@import '@figma/astraui/styles.css';
@import './styles/global.css';
@import 'tailwindcss';
```

**`src/styles/global.css`** (new) — calibration-screen custom tokens:
```css
:root {
  --coach-green: #00E676;           /* correctly positioned — matches HUD screen exactly */
  --coach-amber: #FFB300;           /* needs adjustment — matches HUD screen exactly */
  --coach-overlay-bg: rgba(0,0,0,0.45);
  --coach-silhouette: rgba(255,255,255,0.12);
  --coach-silhouette-aligned: rgba(34,197,94,0.35);
  --coach-ring-track: rgba(255,255,255,0.15);
  --coach-ring-fill: var(--coach-green);
  --coach-card-bg: rgba(0,0,0,0.6);
  --coach-card-border: rgba(255,255,255,0.12);
  --coach-text-status: #ffffff;
}
```

**`src/App.tsx`** — wrap with `ThemeProvider`, render `CalibrationScreen`.

**`src/components/CalibrationScreen.tsx`** (new) — main screen component.

**`src/components/BodyOutlineOverlay.tsx`** (new) — bespoke SVG silhouette (no kit equivalent).

**`src/components/ProgressRing.tsx`** (new) — bespoke SVG countdown ring (no kit equivalent).

### Screen structure

```
<ThemeProvider>                           // AstraUI required wrapper
  <div class="relative w-screen h-screen overflow-hidden bg-black">

    {/* Camera feed layer — full bleed, z-0 */}
    <div class="absolute inset-0 z-0">   // simulated feed: dark gradient + CSS noise texture
    
    {/* Silhouette overlay — z-10, centered */}
    <BodyOutlineOverlay aligned={isAligned} />
    
    {/* No SidebarNavigation — matches HUD screen precedent; sidebar would occlude the body-outline detection zone */}

    {/* Status text — z-20, top-center */}
    <div class="absolute top-0 left-0 right-0 z-20 flex justify-center pt-8">
      <Badge ...>  {/* AstraUI Badge for the status pill */}
    
    {/* Progress ring — z-20, bottom-center */}
    <ProgressRing progress={holdProgress} />
    
    {/* Instruction card — z-20, bottom-center above ring, dismissible */}
    {!dismissed && (
      <div class="absolute bottom-... z-20 ...">   // styled via CSS vars
        <IconButton .../>   {/* AstraUI IconButton for dismiss X */}
    )}
  </div>
</ThemeProvider>
```

### State machine (React state, no library)

```ts
type CalibrationState = 'too-far' | 'too-close' | 'misaligned' | 'aligned' | 'ready'
```

- Cycle through states every ~2.5s for demo purposes (simulates live camera feedback)
- `isAligned = state === 'aligned' || state === 'ready'`
- Status messages and colors mapped from state
- Hold progress: increments from 0→1 over 2s once `aligned`, resets on state change
- Dismiss button hides instruction card

### Component detail

**`BodyOutlineOverlay`** — SVG full-screen, centered human silhouette path:
- Stroke: `var(--coach-silhouette)` when adjusting, `var(--coach-silhouette-aligned)` when aligned
- Thin `strokeWidth={1.5}`, no fill, no glow
- CSS transition on stroke-color

**`ProgressRing`** — 80px SVG circle:
- Track ring: `var(--coach-ring-track)`
- Fill arc: `var(--coach-ring-fill)`, animated via `stroke-dashoffset`
- Center label: `"Hold 2s"` or `"✓"` on complete — AstraUI `text-label-sm` class

**Status text** — AstraUI `Badge` with custom background override via CSS var:
- Amber background when adjusting, green when aligned
- Message: `"Step back until your full body is visible"` | `"Move closer"` | `"Face the camera directly"` | `"Perfect — hold still"`

**Instruction card** — raw `div` with `var(--coach-card-bg)` background (no kit card equivalent for this transparent overlay style):
- Single-line tip: `"Face the camera directly"`
- AstraUI `IconButton` with lucide `X` icon for dismiss
- `rounded-corner-lg border` using `var(--coach-card-border)`

**SidebarNavigation** — kit component, dark surface, overlaid on camera feed left edge:
- Icons: `Home`, `Dumbbell` (or closest: `Activity`), `Settings`
- `footer` slot: `Avatar`

### Kit component usage

| Element | Kit component | Justification |
|---|---|---|
| App wrapper | `ThemeProvider` | Required by setup.md |
| Status pill | `Badge` | Status label use case |
| Dismiss button | `IconButton` | Icon-only action |
| Sidebar rail | omitted | HUD screen precedent: camera-immersion screens have zero persistent chrome; sidebar would shift silhouette off-center and occlude body detection zone |
| Body silhouette | bespoke SVG | No kit equivalent for camera overlay graphics |
| Progress ring | bespoke SVG | No kit equivalent for circular progress |
| Camera bg | raw div | Simulated camera feed, no kit media component fits |
| Instruction card | raw div | Transparent overlay card; `ItemCard` is opaque with thumbnail |

### Typography

All text uses AstraUI type classes: `text-label-sm`, `text-label`, `text-title`. No raw Tailwind `text-sm`/`text-base`.

## Verification

1. Dev server is already running — open the preview panel after implementation
2. Visually confirm: camera feed fills viewport, silhouette centered, status badge color changes on state cycle, progress ring animates, instruction card dismisses
3. Confirm sidebar is visible on the left edge
4. Confirm green/amber color logic is driven by CSS vars (inspect element)
