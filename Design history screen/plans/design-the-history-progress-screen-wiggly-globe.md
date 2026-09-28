# Plan: Gym Form Coach — History/Progress Screen

## Context

The project is a blank React + Vite + Tailwind CSS v4 scaffold. The user is building a gym-form-coach app and wants a history/progress screen that fits an established visual language (dark background, `--coach-green` / `--coach-amber` palette, restrained aesthetic — no glow/neon). The AstraUI kit (`@figma/astraui` v1.0.0) is installed and already reconciled in `package.json`. The `/custom-skills:gym-coach-style` skill is confirmed active.

## Kit Audit (AstraUI)

**Available and used:**
- `SidebarNavigation` + `SidebarButton` — sidebar nav, mandatory on every desktop page
- `Badge` — GOOD/FLAWED quality indicators (see color override below)
- `Avatar` — sidebar footer user avatar
- `ThemeProvider` — required wrapper

**Not in kit (custom builds needed):**
- Chart/Graph — no chart component exists; build a custom SVG polyline trend chart using CSS token colors
- ListItem — no ListItem component; compose custom list rows using AstraUI spacing/typography tokens

## Correction 1: Sidebar Icons — App-Level Navigation Consistency

The sidebar is app-level navigation and must be identical across every screen with only the `active` state changing. Matching the exercise-selection screen exactly:

- `Dumbbell` → exercises (exercise-selection screen, inactive here)
- `BarChart2` → history/progress (**active on this screen**)
- `User` → profile (inactive here)
- Footer: `Settings` icon + `Avatar` (type="initial", initials="U")

No new icons (`History`, `Home`, `Folder`) introduced.

## Correction 2: Background Color — Evidence & Resolution

**Evidence** (grepped from `node_modules/@figma/astraui/dist/styles.css`):
- AstraUI `--brand-tertiary` light mode: `#eaeaff`
- AstraUI `--brand-tertiary` dark mode: `#161621`

`#161621` ≠ `#0f1117` (the exercise-selection screen's `--coach-bg`). Using `bg-brand-tertiary` would produce a provably different background.

**Resolution:** Define `--coach-bg: #0f1117` as a coach token and apply it directly to the canvas `div` via `style={{ backgroundColor: 'var(--coach-bg)' }}`, identical to the exercise-selection screen's approach. No `bg-brand-tertiary` used on this screen.

## Correction 3: Stale Skill Note Removed

The contradictory note stating the skill "is not registered" has been deleted. The skill is confirmed active.

## Badge Color Token Mismatch — Evidence & Resolution

**Evidence** (grepped from `node_modules/@figma/astraui/dist/styles.css`):
- AstraUI `--success`: `#47fc74` (bright lime — NOT `#00E676`)
- AstraUI `--warning`: `#f8d33f` (yellow — NOT `#FFB300`)

**Resolution: scoped CSS override (matching the exercise-selection Start button pattern)**

```tsx
{/* Override kit --success/--warning to coach tokens so badges match set-summary screen */}
<span style={{ '--success': 'var(--coach-green)', '--warning': 'var(--coach-amber)' } as React.CSSProperties}>
  <Badge label="GOOD" variant="success" />
</span>
```

## Skill Directives (`/custom-skills:gym-coach-style`)

- Dark mode only, high-contrast white text
- Clean sans-serif (Instrument Sans via AstraUI kit)
- Accent colors: green = good/success (`--coach-green`), amber = warning (`--coach-amber`)
- Rounded pill-shaped badges (AstraUI Badge uses `rounded-corner-full` already)
- No decorative fonts, no glow, no neon — restrained and precise

## What to Build

### Files Modified
- `src/index.css` — add `@import '@figma/astraui/styles.css'`, add `--coach-green`, `--coach-amber`, `--coach-bg` CSS variables, force dark mode on `html`
- `src/main.tsx` — wrap app with `<ThemeProvider>`
- `src/App.tsx` — render `HistoryScreen` as the primary view
- `src/components/HistoryScreen.tsx` — new: full history/progress screen

### CSS Setup (`src/index.css`)
1. `@import 'tailwindcss';` (first)
2. `@import '@figma/astraui/styles.css';` (second)
3. `:root` block with coach tokens:
   ```css
   :root {
     --coach-green: #00E676;
     --coach-amber: #FFB300;
     --coach-bg: #0f1117;
   }
   ```
4. `html { @apply dark; }` — activates AstraUI dark token set
5. Preserve any existing user-defined `--coach-*` variables (merge, don't overwrite)

### `HistoryScreen` Layout

```
[ SidebarNavigation (60px) ] [ Main content area (flex-1, bg: var(--coach-bg)) ]
                                  ┌─ Header: "Progress" title
                                  ├─ Trend Chart card (SVG polyline)
                                  └─ Session List card (scrollable)
```

**SidebarNavigation (app-level, matches exercise-selection screen):**
```tsx
<SidebarNavigation footer={<><SidebarButton icon={<Settings />} /><Avatar type="initial" initials="U" size="medium" shape="circle" /></>}>
  <SidebarButton icon={<Dumbbell />} />          {/* exercises — inactive */}
  <SidebarButton icon={<BarChart2 />} active />  {/* history — ACTIVE on this screen */}
  <SidebarButton icon={<User />} />              {/* profile — inactive */}
</SidebarNavigation>
```

**Trend Chart (custom SVG inside `bg-surface-bg rounded-corner-lg` card):**
- SVG polyline over last 7 sessions, rep-completion % on Y-axis
- Thin 1.5px stroke, color `var(--coach-green)` via inline SVG `stroke` attribute
- Small 4px radius circular data points at each session coordinate
- Minimal X-axis date labels using `text-video-title text-text-secondary`
- No fills, no gradients, no glow
- Empty state: flat dashed line + "No sessions yet" label centered in the chart area

**Session List (inside `bg-surface-bg rounded-corner-lg` card, scrollable):**
- Reverse-chronological order (newest first)
- Each row is a `<button>` with `w-full flex items-center gap-xl px-xl py-lg hover:bg-bg-hover border-b border-border-secondary`
  - `{/* using <button> instead of kit ItemCard: ItemCard is a fixed-layout media card (thumbnail + duration + spec) incompatible with a single-line data row */}`
  - Left: exercise name (`text-label text-text-primary`) + date (`text-video-title text-text-secondary`)
  - Center: rep count "10 / 10" (`text-label-sm text-text-secondary`)
  - Right: scoped badge + `<ChevronRight className="size-4 text-text-tertiary" strokeWidth={1.5} />`

**Empty State:**
```tsx
{/* Empty state: shown when sessionHistory.length === 0 — new users with no logged sets */}
```
- `BarChart3` lucide icon (`text-text-tertiary`, size 32)
- Text: "No sessions yet — start your first set to see progress here" (`text-label-sm text-text-secondary`)

### Mock Data
```ts
const sessions = [
  { id: 1, exercise: 'Squat',      date: 'Sep 19', repsAchieved: 10, repsTarget: 10, quality: 'GOOD' },
  { id: 2, exercise: 'Bicep Curl', date: 'Sep 18', repsAchieved: 8,  repsTarget: 10, quality: 'FLAWED' },
  { id: 3, exercise: 'Squat',      date: 'Sep 17', repsAchieved: 10, repsTarget: 10, quality: 'GOOD' },
  { id: 4, exercise: 'Bicep Curl', date: 'Sep 15', repsAchieved: 9,  repsTarget: 10, quality: 'FLAWED' },
  { id: 5, exercise: 'Squat',      date: 'Sep 14', repsAchieved: 10, repsTarget: 10, quality: 'GOOD' },
]
```

## Typography Rules
- Use only AstraUI typography classes: `text-title`, `text-heading`, `text-label`, `text-label-sm`, `text-video-title`
- Font family: Instrument Sans via `@figma/astraui/styles.css`
- Do not override `font-family` on `body` if user has defined custom font faces

## Color Usage
- Canvas background: `style={{ backgroundColor: 'var(--coach-bg)' }}` — NOT `bg-brand-tertiary`
- Card surfaces: `bg-surface-bg rounded-corner-lg`
- Chart stroke: `var(--coach-green)` inline on SVG `<polyline stroke>` attribute
- GOOD badge: `<Badge label="GOOD" variant="success" />` wrapped in `--success: var(--coach-green)` override
- FLAWED badge: `<Badge label="FLAWED" variant="warning" />` wrapped in `--warning: var(--coach-amber)` override
- No raw hex strings anywhere except the `:root` token declarations in `index.css`

## Verification
1. Preview panel updates immediately via hot reload
2. Canvas background is visually identical to exercise-selection screen (`#0f1117`)
3. `BarChart2` sidebar icon is active; `Dumbbell` and `User` are inactive
4. Trend chart SVG renders with `--coach-green` polyline
5. GOOD badges render in `--coach-green`, FLAWED in `--coach-amber` (not AstraUI lime/yellow)
6. Toggle `sessions` to `[]` — empty state renders correctly
