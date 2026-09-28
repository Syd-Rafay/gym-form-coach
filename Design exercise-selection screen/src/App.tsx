import { useEffect, useState } from 'react'
import {
  ThemeProvider,
  useTheme,
  SidebarNavigation,
  SidebarButton,
  Button,
  Avatar,
} from '@figma/astraui'
import {
  Dumbbell,
  BarChart2,
  User,
  Settings,
  Zap,
  ArrowDownToLine,
  Plus,
} from 'lucide-react'

/* ─── Exercise data — only two fully-built exercises in the engine ──────── */
const EXERCISES = [
  {
    id: 'bicep-curl',
    name: 'Bicep Curl',
    Icon: Zap,
    descriptor: 'Upper body · Unilateral',
  },
  {
    id: 'squat',
    name: 'Squat',
    Icon: ArrowDownToLine,
    descriptor: 'Lower body · Bilateral',
  },
] as const

type ExerciseId = (typeof EXERCISES)[number]['id']

/* ─── Dark-mode forcer ───────────────────────────────────────────────────── */
function DarkModeSetter() {
  const { setTheme } = useTheme()
  useEffect(() => {
    setTheme('dark')
  }, [setTheme])
  return null
}

/* ─── Exercise card ─────────────────────────────────────────────────────── */
function ExerciseCard({
  name,
  Icon,
  descriptor,
  selected,
  onClick,
}: {
  name: string
  Icon: React.ElementType
  descriptor: string
  selected: boolean
  onClick: () => void
}) {
  return (
    /* using <div> instead of kit Card: AstraUI has no Card or ListItem component in catalog */
    <div
      onClick={onClick}
      className="flex flex-col gap-md rounded-corner-lg p-2xl cursor-pointer transition-all duration-150"
      style={{
        background: 'var(--coach-surface)',
        border: `var(--coach-border-width-selected) solid ${
          selected ? 'var(--coach-border-selected)' : 'var(--coach-border)'
        }`,
        fontFamily: 'var(--coach-font)',
      }}
    >
      {/* Icon area — thin line weight per visual language brief */}
      <div
        className="flex items-center justify-center rounded-corner-md"
        style={{
          width: 48,
          height: 48,
          background: selected
            ? 'rgba(0, 230, 118, 0.10)'
            : 'rgba(255, 255, 255, 0.05)',
          color: selected ? 'var(--coach-green)' : 'var(--coach-text-secondary)',
          transition: 'background 150ms, color 150ms',
        }}
      >
        <Icon size={24} strokeWidth={1.5} />
      </div>

      {/* Name */}
      <span
        className="text-label"
        style={{ color: 'var(--coach-text-primary)' }}
      >
        {name}
      </span>

      {/* Descriptor */}
      <span
        className="text-label-sm"
        style={{ color: 'var(--coach-text-secondary)' }}
      >
        {descriptor}
      </span>
    </div>
  )
}

/* ─── Placeholder card — non-interactive, signals library will grow ──────── */
function PlaceholderCard() {
  return (
    /* using <div> instead of kit Card: AstraUI has no Card or ListItem component in catalog */
    <div
      className="flex flex-col gap-md rounded-corner-lg p-2xl pointer-events-none select-none"
      style={{
        background: 'var(--coach-surface)',
        border: 'var(--coach-border-width) solid var(--coach-border)',
        opacity: 0.3,
        fontFamily: 'var(--coach-font)',
      }}
    >
      <div
        className="flex items-center justify-center rounded-corner-md"
        style={{
          width: 48,
          height: 48,
          background: 'rgba(255, 255, 255, 0.05)',
          color: 'var(--coach-text-muted)',
        }}
      >
        <Plus size={24} strokeWidth={1.5} />
      </div>
      <span className="text-label" style={{ color: 'var(--coach-text-primary)' }}>
        More coming soon
      </span>
      <span className="text-label-sm" style={{ color: 'var(--coach-text-secondary)' }}>
        Exercises are being added
      </span>
    </div>
  )
}

/* ─── Main screen ────────────────────────────────────────────────────────── */
function ExerciseSelectionScreen() {
  const [selectedId, setSelectedId] = useState<ExerciseId | null>(null)

  function handleStart() {
    if (!selectedId) return
    // TODO: navigate to coaching session for selectedId
    console.log('Starting session for:', selectedId)
  }

  return (
    <div
      className="flex h-screen"
      style={{ background: 'var(--coach-bg)', fontFamily: 'var(--coach-font)' }}
    >
      {/* ── Sidebar (AstraUI kit — required on every desktop page) ── */}
      <SidebarNavigation
        footer={
          <>
            <SidebarButton
              icon={<Settings className="size-full" strokeWidth={1.5} />}
            />
            {/* using Avatar: closest kit component for user identity in sidebar footer */}
            <Avatar type="placeholder" size="medium" shape="circle" />
          </>
        }
      >
        <SidebarButton
          active
          icon={<Dumbbell className="size-full" strokeWidth={1.5} />}
        />
        <SidebarButton
          icon={<BarChart2 className="size-full" strokeWidth={1.5} />}
        />
        <SidebarButton
          icon={<User className="size-full" strokeWidth={1.5} />}
        />
      </SidebarNavigation>

      {/* ── Main content ── */}
      <main
        className="flex flex-1 flex-col p-2xl gap-2xl overflow-y-auto"
      >
        {/* Header */}
        <div className="flex flex-col gap-xs">
          <h1
            className="text-title"
            style={{ color: 'var(--coach-text-primary)' }}
          >
            Select Exercise
          </h1>
          <p
            className="text-label-sm"
            style={{ color: 'var(--coach-text-secondary)' }}
          >
            Choose an exercise to begin your coaching session.
          </p>
        </div>

        {/* Exercise grid — 2-column, scales to accommodate more cards */}
        <div className="grid grid-cols-2 gap-xl">
          {EXERCISES.map((ex) => (
            <ExerciseCard
              key={ex.id}
              name={ex.name}
              Icon={ex.Icon}
              descriptor={ex.descriptor}
              selected={selectedId === ex.id}
              onClick={() =>
                setSelectedId((prev) => (prev === ex.id ? null : ex.id))
              }
            />
          ))}
          <PlaceholderCard />
        </div>

        {/* Spacer pushes Start button toward bottom on taller viewports */}
        <div className="flex-1" />

        {/* Start button — wrapper div cascades --brand-primary to kit Button,
            producing --coach-green (#00E676) instead of default purple (#5250f3).
            Verified pattern from set-summary screen. */}
        <div
          style={
            selectedId
              ? ({ '--brand-primary': 'var(--coach-green)' } as React.CSSProperties)
              : undefined
          }
        >
          <Button
            variant="primary"
            disabled={!selectedId}
            onClick={handleStart}
          >
            Start Session
          </Button>
        </div>
      </main>
    </div>
  )
}

/* ─── Root ───────────────────────────────────────────────────────────────── */
export default function App() {
  return (
    <ThemeProvider>
      <DarkModeSetter />
      <ExerciseSelectionScreen />
    </ThemeProvider>
  )
}
