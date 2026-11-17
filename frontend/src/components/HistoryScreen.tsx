import React from 'react'
import { Badge } from '@figma/astraui'
import { ChevronRight, BarChart3, TrendingUp, Dumbbell } from 'lucide-react'
import AppSidebar, { NavSection } from './AppSidebar'

type Quality = 'GOOD' | 'FLAWED'

interface Session {
  id: number
  exercise: string
  date: string
  repsAchieved: number
  repsTarget: number
  quality: Quality
  faults?: string
}

const SESSIONS_DATA: Session[] = [
  { id: 1, exercise: 'Bicep Curl', date: 'Today, 4:15 PM', repsAchieved: 10, repsTarget: 10, quality: 'GOOD' },
  { id: 2, exercise: 'Bicep Curl', date: 'Yesterday', repsAchieved: 8,  repsTarget: 10, quality: 'FLAWED', faults: 'Elbow flare on reps 6-8' },
  { id: 3, exercise: 'Squat',      date: 'Oct 14', repsAchieved: 12, repsTarget: 12, quality: 'GOOD' },
  { id: 4, exercise: 'Bicep Curl', date: 'Oct 12', repsAchieved: 9,  repsTarget: 10, quality: 'FLAWED', faults: 'Hip swing momentum' },
  { id: 5, exercise: 'Bicep Curl', date: 'Oct 10', repsAchieved: 10, repsTarget: 10, quality: 'GOOD' },
  { id: 6, exercise: 'Squat',      date: 'Oct 08', repsAchieved: 10, repsTarget: 10, quality: 'GOOD' },
]

// --- Trend Chart ---
const CHART_W = 540
const CHART_H = 120
const PAD_L = 16
const PAD_R = 16
const PAD_T = 16
const PAD_B = 28

function TrendChart({ data }: { data: Session[] }) {
  if (data.length === 0) {
    return (
      <div className="relative w-full flex items-center justify-center" style={{ height: CHART_H + PAD_B }}>
        <span className="text-sm text-white/40">No sessions recorded yet</span>
      </div>
    )
  }

  // Left to right: oldest to newest
  const ordered = [...data].reverse()
  const pcts = ordered.map(s => Math.min(1, s.repsAchieved / s.repsTarget))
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
      {/* Background guide lines */}
      <line
        x1={PAD_L}
        y1={PAD_T}
        x2={CHART_W - PAD_R}
        y2={PAD_T}
        stroke="rgba(255,255,255,0.06)"
        strokeDasharray="4 4"
      />
      <line
        x1={PAD_L}
        y1={PAD_T + CHART_H}
        x2={CHART_W - PAD_R}
        y2={PAD_T + CHART_H}
        stroke="rgba(255,255,255,0.06)"
        strokeDasharray="4 4"
      />

      {/* Polyline */}
      <polyline
        points={points}
        fill="none"
        stroke="var(--coach-green)"
        strokeWidth={2}
        strokeLinejoin="round"
        strokeLinecap="round"
      />

      {/* Data points */}
      {ordered.map((s, i) => (
        <circle
          key={i}
          cx={toX(i)}
          cy={toY(pcts[i])}
          r={s.quality === 'GOOD' ? 4.5 : 4}
          fill={s.quality === 'GOOD' ? 'var(--coach-green)' : 'var(--coach-amber)'}
          stroke="#0f1117"
          strokeWidth={2}
        />
      ))}

      {/* X-axis date labels */}
      {ordered.map((s, i) => (
        <text
          key={i}
          x={toX(i)}
          y={CHART_H + PAD_T + 18}
          textAnchor="middle"
          fill="rgba(255,255,255,0.4)"
          fontSize={10}
          fontFamily="var(--coach-font)"
        >
          {s.date.split(',')[0]}
        </text>
      ))}
    </svg>
  )
}

function QualityBadge({ quality }: { quality: Quality }) {
  if (quality === 'GOOD') {
    return (
      <span style={{ '--success': 'var(--coach-green)' } as React.CSSProperties}>
        <Badge label="GOOD" variant="success" />
      </span>
    )
  }
  return (
    <span style={{ '--warning': 'var(--coach-amber)' } as React.CSSProperties}>
      <Badge label="FLAWED" variant="warning" />
    </span>
  )
}

interface HistoryScreenProps {
  onNavigate: (section: NavSection) => void
  onStartNewWorkout: () => void
}

export default function HistoryScreen({ onNavigate, onStartNewWorkout }: HistoryScreenProps) {
  const goodCount = SESSIONS_DATA.filter(s => s.quality === 'GOOD').length
  const totalReps = SESSIONS_DATA.reduce((acc, s) => acc + s.repsAchieved, 0)

  return (
    <div
      className="flex h-screen w-screen overflow-hidden"
      style={{ backgroundColor: 'var(--coach-bg)', fontFamily: 'var(--coach-font)' }}
    >
      <AppSidebar activeSection="history" onNavigate={onNavigate} />

      <main className="flex flex-1 flex-col overflow-y-auto p-2xl gap-2xl">
        {/* Header */}
        <div className="flex items-center justify-between">
          <div className="flex flex-col gap-xs">
            <div className="flex items-center gap-3">
              <h1 className="text-title text-text-primary">Workout History & Progress</h1>
              <span className="rounded-full bg-amber-500/10 border border-amber-500/30 px-2.5 py-0.5 text-xs text-amber-400 font-semibold">
                Simulated preview
              </span>
            </div>
            <p className="text-label-sm text-text-secondary">
              Review your repetition consistency and biomechanical form trends over time.
            </p>
          </div>

          <button
            onClick={onStartNewWorkout}
            className="flex items-center gap-2 rounded-full bg-[var(--coach-green)] px-4 py-2 text-sm font-semibold text-black transition-transform hover:scale-105 active:scale-95"
          >
            <Dumbbell size={16} />
            <span>New Session</span>
          </button>
        </div>

        {/* Quick KPI stats row */}
        <div className="grid grid-cols-3 gap-lg max-w-3xl">
          <div className="rounded-xl border border-white/8 bg-surface-bg p-lg flex flex-col gap-1">
            <span className="text-xs text-text-secondary uppercase tracking-wider">Total Reps</span>
            <span className="text-2xl font-bold text-white">{totalReps}</span>
          </div>
          <div className="rounded-xl border border-white/8 bg-surface-bg p-lg flex flex-col gap-1">
            <span className="text-xs text-text-secondary uppercase tracking-wider">Form Accuracy</span>
            <span className="text-2xl font-bold text-[var(--coach-green)]">
              {Math.round((goodCount / SESSIONS_DATA.length) * 100)}%
            </span>
          </div>
          <div className="rounded-xl border border-white/8 bg-surface-bg p-lg flex flex-col gap-1">
            <span className="text-xs text-text-secondary uppercase tracking-wider">Recorded Sets</span>
            <span className="text-2xl font-bold text-white">{SESSIONS_DATA.length}</span>
          </div>
        </div>

        {/* Trend chart card */}
        <div className="rounded-corner-lg border border-white/8 bg-surface-bg p-xl max-w-3xl flex flex-col gap-md">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <TrendingUp size={18} className="text-[var(--coach-green)]" />
              <span className="text-label text-text-primary">Rep Completion & Consistency</span>
            </div>
            <span className="text-label-sm text-text-secondary">Last {SESSIONS_DATA.length} sessions</span>
          </div>

          <TrendChart data={SESSIONS_DATA} />
        </div>

        {/* Session list card */}
        <div className="rounded-corner-lg border border-white/8 bg-surface-bg max-w-3xl flex flex-col overflow-hidden">
          <div className="px-xl py-lg border-b border-border-secondary flex items-center justify-between">
            <span className="text-label text-text-primary font-medium">Recent Sessions</span>
            <span className="text-xs text-text-secondary">Logged from live sessions and video reviews</span>
          </div>

          <div className="divide-y divide-border-secondary">
            {SESSIONS_DATA.map(session => (
              <div
                key={session.id}
                className="flex items-center justify-between px-xl py-lg transition-colors hover:bg-white/5"
              >
                <div className="flex flex-col gap-0.5">
                  <div className="flex items-center gap-2">
                    <span className="text-label text-text-primary font-medium">{session.exercise}</span>
                    <QualityBadge quality={session.quality} />
                  </div>
                  <span className="text-xs text-text-secondary">{session.date}</span>
                  {session.faults && (
                    <span className="text-xs text-[var(--coach-amber)] mt-0.5">Notice: {session.faults}</span>
                  )}
                </div>

                <div className="flex items-center gap-4">
                  <span className="text-label-sm font-semibold text-text-secondary">
                    {session.repsAchieved} / {session.repsTarget} reps
                  </span>
                  <ChevronRight size={16} className="text-text-tertiary" />
                </div>
              </div>
            ))}
          </div>
        </div>
      </main>
    </div>
  )
}
