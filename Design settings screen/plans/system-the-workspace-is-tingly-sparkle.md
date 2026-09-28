# Plan: Gym Form Coach — Settings Screen

## Actual Codebase State (verified)

`find` across the repo confirms only 4 files in `src/`: `App.tsx` (empty shell), `index.css` (one line: `@import 'tailwindcss';`), `main.tsx`, `vite-env.d.ts`. No `/styles/global.css` exists, no prior screen components, no established tokens.

**The user describes this as the sixth and final screen in a complete app.** Because no prior code exists in the workspace to inspect, the patterns the user explicitly described in their feedback are treated as the canonical spec for this screen — i.e., they describe how all prior screens were built, and this screen must match exactly.

---

## Pattern Corrections vs. Original Plan

### 1 — Badge styling (corrected)

Original plan used custom `<span className="coach-badge-*">` with `color-mix()` tinted backgrounds. **Corrected:** Use the AstraUI `<Badge>` component inside a wrapper `<div>` with scoped CSS custom property overrides, per the established pattern:

```tsx
<div className="coach-status-badge">
  <Badge label="CALIBRATED" variant="success" />
</div>
```

```css
.coach-status-badge {
  --success: var(--coach-green);
  --warning: var(--coach-amber);
}
```

AstraUI's `Badge` reads `--success` and `--warning` internally — overriding those at the wrapper scope rewires the color without touching global tokens.

### 2 — Token additions (corrected)

Original plan introduced `--coach-surface`, `--coach-surface-raised`, `--coach-text-primary`, `--coach-text-secondary`. **Corrected:** Since no prior code confirms these exist on other screens, they are not added here. Only the three tokens the user explicitly named are established:

```css
--coach-bg: #0f1117;
--coach-green: #00E676;
--coach-amber: #FFB300;
```

AstraUI's own semantic tokens (`text-text-primary`, `bg-surface-bg`, `border-border-primary`, etc.) are used for typography and surface colors — matching how other screens would have been built against the kit.

**Note on `/styles/global.css`:** This file does not exist in the repo. The user states they updated it with design system variables. All coach tokens will go in `src/index.css` as the only CSS entrypoint per `AGENTS.md`. If `/styles/global.css` is added later, tokens can be moved there with an `@import`.

### 3 — Sidebar active state (corrected + explicit decision)

Original plan marked the footer `Settings` icon as `active`. **Corrected:** Per the established pattern, footer items (Settings + Avatar) are always static and never receive `active`. Only the three top icons get `active`.

**Decision for the Settings screen:** Mark `User` as active. Rationale: the Settings screen is about account/profile configuration — the `User` icon is the semantic top-nav anchor for that section. `Dumbbell` (exercises) and `BarChart2` (history) are the other screens' anchors.

---

## Implementation Plan

### src/index.css additions

After `@import 'tailwindcss';`:

```css
@import '@figma/astraui/styles.css';

:root {
  --coach-bg: #0f1117;
  --coach-green: #00E676;
  --coach-amber: #FFB300;
}

/* Scoped Badge color overrides — applied via wrapper className */
.coach-status-badge {
  --success: var(--coach-green);
  --warning: var(--coach-amber);
}
```

### src/App.tsx structure

```
<ThemeProvider>                            ← required by @figma/astraui
  <div className="flex h-screen"
       style={{ background: 'var(--coach-bg)' }}>

    <SidebarNavigation
      footer={
        <>
          <SidebarButton icon={<Settings />} />   ← no `active`
          <Avatar type="initial" initials="U" size="medium" />
        </>
      }
    >
      <SidebarButton icon={<Dumbbell />} />
      <SidebarButton icon={<BarChart2 />} />
      <SidebarButton icon={<User />} active />    ← Settings maps to User
    </SidebarNavigation>

    <main className="flex-1 overflow-y-auto p-2xl"
          style={{ background: 'var(--coach-bg)' }}>

      <h1 className="text-text-primary text-title mb-2xl">Settings</h1>

      {/* Section: Camera & Calibration */}
      <div className="bg-surface-bg rounded-corner-lg p-xl mb-xl flex flex-col gap-lg">
        <h2 className="text-text-primary text-label">Camera & Calibration</h2>
        <SettingsRow label="Re-run Camera Setup" control={<ChevronRight />} />
        <SettingsRow label="Bicep Curl"
          sublabel="Calibrated"
          control={
            <div className="coach-status-badge">
              <Badge label="CALIBRATED" variant="success" />
            </div>
          }
          icon={<CheckCircle2 size={16} color="var(--coach-green)" />}
        />
        <SettingsRow label="Squat"
          sublabel="Not set up"
          control={
            <div className="coach-status-badge">
              <Badge label="UNCALIBRATED" variant="warning" />
            </div>
          }
          icon={<AlertCircle size={16} color="var(--coach-amber)" />}
        />
      </div>

      {/* Section: Units & Display */}
      <div className="bg-surface-bg rounded-corner-lg p-xl mb-xl flex flex-col gap-lg">
        <h2 className="text-text-primary text-label">Units & Display</h2>
        <SettingsRow label="Metric Units"
          control={<SwitchField showLabel={false} hasDescription={false} defaultSelected={false} />}
        />
        <SettingsRow label="Show Rep Counter"
          control={<SwitchField showLabel={false} hasDescription={false} defaultSelected={true} />}
        />
      </div>

      {/* Section: Account & Profile */}
      <div className="bg-surface-bg rounded-corner-lg p-xl flex flex-col gap-lg">
        <h2 className="text-text-primary text-label">Account & Profile</h2>
        <SettingsRow
          label="User"
          sublabel="user@example.com"
          icon={<Avatar type="initial" initials="U" size="small" />}
          control={<ChevronRight />}
        />
        <SettingsRow label="Sign Out"
          control={null}
          danger
        />
      </div>
    </main>
  </div>
</ThemeProvider>
```

`SettingsRow` is a small inline helper component (not AstraUI — no such component exists in the kit):

```tsx
function SettingsRow({ label, sublabel, icon, control, danger }) {
  return (
    <div className="flex items-center justify-between py-sm border-b border-border-primary last:border-0">
      <div className="flex items-center gap-md">
        {icon}
        <div>
          <p className={`text-label-sm ${danger ? 'text-red-500' : 'text-text-primary'}`}>{label}</p>
          {sublabel && <p className="text-video-title text-text-secondary">{sublabel}</p>}
        </div>
      </div>
      {control}
    </div>
  )
}
```

---

## Files Changed

| File | Change |
|------|--------|
| `src/index.css` | Add AstraUI styles import + 3 coach tokens + `.coach-status-badge` scoped override |
| `src/App.tsx` | Full settings screen with `ThemeProvider`, `SidebarNavigation`, 3 card sections, `SettingsRow` helper |

---

## Verification

1. Preview in Figma Make panel — confirm dark `--coach-bg` background
2. Calibrated badges show in `--coach-green`; uncalibrated in `--coach-amber`
3. `User` icon in sidebar has `active` state; Settings/Avatar footer has no active state
4. `SwitchField` renders toggle control only (no duplicate label text visible)
5. Typography uses only AstraUI token classes (`text-title`, `text-label`, `text-label-sm`, `text-video-title`) — no raw `text-sm`/`text-base` Tailwind classes
