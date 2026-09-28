import { SidebarNavigation, SidebarButton, Avatar, Badge } from '@figma/astraui'
import { Dumbbell, BarChart2, User, Settings, ChevronRight, BarChart3 } from 'lucide-react'

type Quality = 'GOOD' | 'FLAWED'

interface Session {
  id: number
  exercise: string
  date: string
  repsAchieved: number
  repsTarget: number
  quality: Quality
}

const sessions: Session[] = [
  { id: 1, exercise: 'Squat',      date: 'Sep 19', repsAchieved: 10, repsTarget: 10, quality: 'GOOD' },
  { id: 2, exercise: 'Bicep Curl', date: 'Sep 18', repsAchieved: 8,  repsTarget: 10, quality: 'FLAWED' },
  { id: 3, exercise: 'Squat',      date: 'Sep 17', repsAchieved: 10, repsTarget: 10, quality: 'GOOD' },
  { id: 4, exercise: 'Bicep Curl', date: 'Sep 15', repsAchieved: 9,  repsTarget: 10, quality: 'FLAWED' },
  { id: 5, exercise: 'Squat',      date: 'Sep 14', repsAchieved: 10, repsTarget: 10, quality: 'GOOD' },
]

// --- Trend Chart ---

const CHART_W = 480
const CHART_H = 120
const PAD_L = 8
const PAD_R = 8
const PAD_T = 16
const PAD_B = 32

function TrendChart({ data }: { data: Session[] }) {
  const isEmpty = data.length === 0

  if (isEmpty) {
    return (
      <div className="relative w-full" style={{ height: CHART_H + PAD_B }}>
        <svg
          viewBox={`0 0 ${CHART_W} ${CHART_H + PAD_B}`}
          className="w-full h-full"
          aria-hidden="true"
        >
          {/* Dashed flat line for empty state */}
          <line
            x1={PAD_L}
            y1={PAD_T + CHART_H / 2}
            x2={CHART_W - PAD_R}
            y2={PAD_T + CHART_H / 2}
            stroke="var(--border-primary)"
            strokeWidth={1.5}
            strokeDasharray="4 4"
          />
        </svg>
        <div className="absolute inset-0 flex items-center justify-center">
          <span className="text-video-title text-text-tertiary">No sessions yet</span>
        </div>
      </div>
    )
  }

  // Compute polyline points — newest last so line reads left-to-right oldest→newest
  const ordered = [...data].reverse()
  const pcts = ordered.map(s => s.repsAchieved / s.repsTarget)
  const n = ordered.length
  const stepX = n > 1 ? (CHART_W - PAD_L - PAD_R) / (n - 1) : 0

  const toX = (i: number) => PAD_L + i * stepX
  const toY = (pct: number) => PAD_T + CHART_H - pct * CHART_H

  const points = ordered.map((_, i) => `${toX(i)},${toY(pcts[i])}`).join(' ')

  return (
    <svg
      viewBox={`0 0 ${CHART_W} ${CHART_H + PAD_B}`}
      className="w-full"
      style={{ height: CHART_H + PAD_B }}
      aria-label="Rep completion trend"
    >
      {/* Polyline — thin, coach green, no fill */}
      <polyline
        points={points}
        fill="none"
        stroke="var(--coach-green)"
        strokeWidth={1.5}
        strokeLinejoin="round"
        strokeLinecap="round"
      />

      {/* Data points */}
      {ordered.map((_, i) => (
        <circle
          key={i}
          cx={toX(i)}
          cy={toY(pcts[i])}
          r={4}
          fill="var(--coach-green)"
        />
      ))}

      {/* X-axis date labels */}
      {ordered.map((s, i) => (
        <text
          key={i}
          x={toX(i)}
          y={CHART_H + PAD_T + 18}
          textAnchor="middle"
          fill="var(--text-secondary)"
          fontSize={10}
          fontFamily="Instrument Sans, system-ui, sans-serif"
        >
          {s.date}
        </text>
      ))}
    </svg>
  )
}

// --- Quality Badge (scoped color override) ---

function QualityBadge({ quality }: { quality: Quality }) {
  if (quality === 'GOOD') {
    return (
      // Override kit --success to coach-green so badge matches set-summary screen
      <span style={{ '--success': 'var(--coach-green)' } as React.CSSProperties}>
        <Badge label="GOOD" variant="success" />
      </span>
    )
  }
  return (
    // Override kit --warning to coach-amber so badge matches set-summary screen
    <span style={{ '--warning': 'var(--coach-amber)' } as React.CSSProperties}>
      <Badge label="FLAWED" variant="warning" />
    </span>
  )
}

// --- Session Row ---

function SessionRow({ session }: { session: Session }) {
  return (
    /* using <button> instead of kit ItemCard: ItemCard is a fixed-layout media card
       (thumbnail + duration + spec) incompatible with a single-line data row */
    <button
      type="button"
      className="w-full flex items-center gap-xl px-xl py-lg hover:bg-bg-hover border-b border-border-secondary text-left transition-colors"
    >
      {/* Left: exercise name + date */}
      <div className="flex flex-col gap-xs flex-1 min-w-0">
        <span className="text-label text-text-primary truncate">{session.exercise}</span>
        <span className="text-video-title text-text-secondary">{session.date}</span>
      </div>

      {/* Center: rep count */}
      <span className="text-label-sm text-text-secondary shrink-0">
        {session.repsAchieved}&nbsp;/&nbsp;{session.repsTarget}
      </span>

      {/* Right: quality badge + chevron */}
      <div className="flex items-center gap-md shrink-0">
        <QualityBadge quality={session.quality} />
        <ChevronRight className="size-4 text-text-tertiary" strokeWidth={1.5} />
      </div>
    </button>
  )
}

// --- History Screen ---

export default function HistoryScreen() {
  return (
    <div
      className="flex h-screen w-screen overflow-hidden"
      style={{ backgroundColor: 'var(--coach-bg)' }}
    >
      {/* Sidebar — app-level nav, identical across every screen; only active state differs */}
      <SidebarNavigation
        footer={
          <>
            <SidebarButton icon={<Settings className="size-full" strokeWidth={1.5} />} />
            <Avatar type="initial" initials="U" size="medium" shape="circle" />
          </>
        }
      >
        {/* Dumbbell → exercise-selection screen (inactive here) */}
        <SidebarButton icon={<Dumbbell className="size-full" strokeWidth={1.5} />} />
        {/* BarChart2 → history/progress — ACTIVE on this screen */}
        <SidebarButton icon={<BarChart2 className="size-full" strokeWidth={1.5} />} active />
        {/* User → profile (inactive here) */}
        <SidebarButton icon={<User className="size-full" strokeWidth={1.5} />} />
      </SidebarNavigation>

      {/* Main content */}
      <main className="flex flex-col flex-1 overflow-hidden p-2xl gap-xl">
        {/* Page header */}
        <h1 className="text-title text-text-primary">Progress</h1>

        {/* Trend chart card */}
        <div className="bg-surface-bg rounded-corner-lg p-xl shrink-0">
          <p className="text-label-sm text-text-secondary mb-lg">Rep completion — last {sessions.length} sessions</p>
          <TrendChart data={sessions} />
        </div>

        {/* Session list card */}
        <div className="bg-surface-bg rounded-corner-lg flex-1 overflow-hidden flex flex-col">
          <div className="px-xl py-lg border-b border-border-secondary shrink-0">
            <span className="text-label text-text-primary">Recent sessions</span>
          </div>

          <div className="overflow-y-auto flex-1">
            {/* Empty state: shown when sessions.length === 0 — new users with no logged sets */}
            {sessions.length === 0 ? (
              <div className="flex flex-col items-center justify-center gap-lg h-full py-2xl">
                <BarChart3 size={32} className="text-text-tertiary" strokeWidth={1.5} />
                <span className="text-label-sm text-text-secondary text-center">
                  No sessions yet — start your first set to see progress here
                </span>
              </div>
            ) : (
              sessions.map(session => (
                <SessionRow key={session.id} session={session} />
              ))
            )}
          </div>
        </div>
      </main>
    </div>
  )
}
