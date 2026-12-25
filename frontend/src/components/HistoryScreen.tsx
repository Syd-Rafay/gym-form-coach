import React, { useEffect, useState } from 'react'
import { Badge } from '@figma/astraui'
import {
  ChevronRight,
  TrendingUp,
  Dumbbell,
  Download,
  RefreshCw,
  FileVideo,
  FileSpreadsheet,
  AlertCircle,
  ExternalLink,
} from 'lucide-react'
import AppSidebar, { NavSection } from './AppSidebar'
import { fetchRuns, fetchRun, repredictRun, RunItem, AnalysisResult } from '../api/client'

type Quality = 'GOOD' | 'FLAWED'

const CHART_W = 540
const CHART_H = 120
const PAD_L = 16
const PAD_R = 16
const PAD_T = 16
const PAD_B = 28

function TrendChart({ runs }: { runs: RunItem[] }) {
  if (runs.length === 0) {
    return (
      <div className="relative w-full flex items-center justify-center" style={{ height: CHART_H + PAD_B }}>
        <span className="text-sm text-white/40">No session data available</span>
      </div>
    )
  }

  // Left to right: oldest to newest
  const ordered = [...runs].reverse()
  const pcts = ordered.map(r => {
    const total = r.n_reps || 1
    const good = r.class_counts?.good || 0
    return Math.min(1, good / total)
  })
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

      <polyline
        points={points}
        fill="none"
        stroke="var(--coach-green)"
        strokeWidth={2}
        strokeLinejoin="round"
        strokeLinecap="round"
      />

      {ordered.map((r, i) => {
        const isGood = (r.class_counts?.good || 0) >= (r.n_reps || 1) * 0.7
        return (
          <circle
            key={r.id || i}
            cx={toX(i)}
            cy={toY(pcts[i])}
            r={4.5}
            fill={isGood ? 'var(--coach-green)' : 'var(--coach-amber)'}
            stroke="#0f1117"
            strokeWidth={2}
          />
        )
      })}

      {ordered.map((r, i) => {
        const d = new Date(r.timestamp)
        const dateStr = isNaN(d.getTime()) ? 'Run' : `${d.getMonth() + 1}/${d.getDate()}`
        return (
          <text
            key={r.id || i}
            x={toX(i)}
            y={CHART_H + PAD_T + 18}
            textAnchor="middle"
            fill="rgba(255,255,255,0.4)"
            fontSize={10}
            fontFamily="var(--coach-font)"
          >
            {dateStr}
          </text>
        )
      })}
    </svg>
  )
}

interface HistoryScreenProps {
  onNavigate: (section: NavSection) => void
  onStartNewWorkout: () => void
  onOpenRun?: (result: AnalysisResult) => void
}

export default function HistoryScreen({
  onNavigate,
  onStartNewWorkout,
  onOpenRun,
}: HistoryScreenProps) {
  const [runs, setRuns] = useState<RunItem[]>([])
  const [loading, setLoading] = useState(true)
  const [actionLoadingId, setActionLoadingId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    loadRuns()
  }, [])

  async function loadRuns() {
    setLoading(true)
    setError(null)
    try {
      const data = await fetchRuns()
      setRuns(data)
    } catch (err) {
      console.error('Failed to load runs:', err)
      setError(String(err))
    } finally {
      setLoading(false)
    }
  }

  async function handleViewRun(runId: string) {
    if (!onOpenRun) return
    setActionLoadingId(runId)
    try {
      const res = await fetchRun(runId)
      onOpenRun(res)
    } catch (err) {
      alert(`Could not open run: ${err}`)
    } finally {
      setActionLoadingId(null)
    }
  }

  async function handleRepredict(e: React.MouseEvent, runId: string) {
    e.stopPropagation()
    setActionLoadingId(runId)
    try {
      const res = await repredictRun(runId)
      await loadRuns()
      if (onOpenRun) {
        onOpenRun(res)
      }
    } catch (err) {
      alert(`Re-run failed: ${err}`)
    } finally {
      setActionLoadingId(null)
    }
  }

  const totalReps = runs.reduce((acc, r) => acc + (r.n_reps || 0), 0)
  const totalGood = runs.reduce((acc, r) => acc + (r.class_counts?.good || 0), 0)
  const formAccuracy = totalReps > 0 ? Math.round((totalGood / totalReps) * 100) : 0

  return (
    <div
      className="flex h-screen w-screen overflow-hidden"
      style={{ backgroundColor: 'var(--coach-bg)', fontFamily: 'var(--coach-font)' }}
    >
      <AppSidebar activeSection="history" onNavigate={onNavigate} />

      <main className="flex flex-1 flex-col overflow-y-auto p-2xl">
        <div className="w-full max-w-5xl mx-auto flex flex-col gap-2xl">
        {/* Header */}
        <div className="flex items-center justify-between">
          <div className="flex flex-col gap-xs">
            <div className="flex items-center gap-3">
              <h1 className="text-title text-text-primary">Workout History & Saved Runs</h1>
            </div>
            <p className="text-label-sm text-text-secondary">
              Review saved video analysis and per-rep CSV evaluation runs.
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

        {error && (
          <div className="rounded-xl border border-red-500/20 bg-red-500/10 p-4 text-xs text-red-300 flex items-center gap-2">
            <AlertCircle size={16} className="text-red-400 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Quick KPI stats row */}
        <div className="grid grid-cols-3 gap-lg">
          <div className="rounded-xl border border-white/8 bg-surface-bg p-lg flex flex-col gap-1">
            <span className="text-xs text-text-secondary uppercase tracking-wider">Total Reps</span>
            <span className="text-2xl font-bold text-white">{totalReps}</span>
          </div>
          <div className="rounded-xl border border-white/8 bg-surface-bg p-lg flex flex-col gap-1">
            <span className="text-xs text-text-secondary uppercase tracking-wider">Form Accuracy</span>
            <span className="text-2xl font-bold text-[var(--coach-green)]">
              {formAccuracy}%
            </span>
          </div>
          <div className="rounded-xl border border-white/8 bg-surface-bg p-lg flex flex-col gap-1">
            <span className="text-xs text-text-secondary uppercase tracking-wider">Saved Runs</span>
            <span className="text-2xl font-bold text-white">{runs.length}</span>
          </div>
        </div>

        {/* Trend chart card */}
        <div className="rounded-corner-lg border border-white/8 bg-surface-bg p-xl flex flex-col gap-md">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <TrendingUp size={18} className="text-[var(--coach-green)]" />
              <span className="text-label text-text-primary">Form Quality & Rep Completion</span>
            </div>
            <span className="text-label-sm text-text-secondary">
              {runs.length === 0 ? 'No runs' : `Last ${runs.length} runs`}
            </span>
          </div>

          <TrendChart runs={runs} />
        </div>

        {/* Session list card */}
        <div className="rounded-corner-lg border border-white/8 bg-surface-bg flex flex-col overflow-hidden">
          <div className="px-xl py-lg border-b border-border-secondary flex items-center justify-between">
            <span className="text-label text-text-primary font-medium">Saved Evaluation Runs</span>
            <span className="text-xs text-text-secondary">Click row to open Set Summary</span>
          </div>

          {loading ? (
            <div className="p-8 text-center text-sm text-white/50">Loading saved runs...</div>
          ) : runs.length === 0 ? (
            <div className="flex flex-col items-center justify-center p-12 text-center gap-3">
              <div className="flex size-12 items-center justify-center rounded-full bg-white/5 text-white/40">
                <Dumbbell size={24} />
              </div>
              <p className="text-sm font-medium text-white/80">No workout runs recorded yet</p>
              <p className="text-xs text-white/40 max-w-sm">
                Upload a bicep curl video or per-rep CSV in Review Mode to evaluate your form and record runs here.
              </p>
              <button
                onClick={onStartNewWorkout}
                className="mt-2 rounded-full border border-white/10 bg-white/5 px-4 py-2 text-xs font-semibold text-white hover:bg-white/10"
              >
                Upload Video or CSV
              </button>
            </div>
          ) : (
            <div className="divide-y divide-border-secondary">
              {runs.map((r) => {
                const isCsv = r.source === 'csv'
                const goodReps = r.class_counts?.good || 0
                const rejectedCount = r.rejected_count ?? 0
                const hasRejection = rejectedCount > 0
                const isGood = goodReps >= (r.n_reps || 1) * 0.7
                const dateStr = new Date(r.timestamp).toLocaleString(undefined, {
                  month: 'short',
                  day: 'numeric',
                  hour: '2-digit',
                  minute: '2-digit',
                })

                let badgeLabel = isGood ? 'GOOD FORM' : 'FAULTS DETECTED'
                let badgeVariant: 'success' | 'warning' | 'secondary' = isGood ? 'success' : 'warning'
                if (hasRejection) {
                  badgeLabel = `${rejectedCount} reps not scored`
                  badgeVariant = 'secondary'
                }

                return (
                  <div
                    key={r.id}
                    onClick={() => handleViewRun(r.id)}
                    className="flex items-center justify-between px-xl py-lg transition-colors hover:bg-white/5 cursor-pointer group"
                  >
                    <div className="flex flex-col gap-1">
                      <div className="flex items-center gap-2">
                        {/* Source Tag */}
                        <span
                          className={`flex items-center gap-1 rounded-md px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider ${
                            isCsv
                              ? 'bg-sky-500/10 border border-sky-500/30 text-sky-400'
                              : 'bg-indigo-500/10 border border-indigo-500/30 text-indigo-400'
                          }`}
                        >
                          {isCsv ? <FileSpreadsheet size={10} /> : <FileVideo size={10} />}
                          <span>{r.source.toUpperCase()}</span>
                        </span>

                        <span className="text-sm font-semibold text-white group-hover:text-[var(--coach-green)] transition-colors">
                          {r.original_filename}
                        </span>

                        <span
                          style={
                            {
                              '--success': 'var(--coach-green)',
                              '--warning': 'var(--coach-amber)',
                            } as React.CSSProperties
                          }
                        >
                          <Badge
                            label={badgeLabel}
                            variant={badgeVariant}
                          />
                        </span>
                      </div>

                      <div className="flex items-center gap-3 text-xs text-white/50">
                        <span>{dateStr}</span>
                        <span>•</span>
                        <span>
                          {hasRejection
                            ? `${rejectedCount} reps not scored`
                            : `${goodReps} / ${r.n_reps} clean reps`}
                        </span>
                        <span>•</span>
                        <span>Fit: {r.training_row_count || 367} rows</span>
                      </div>
                    </div>

                    {/* Actions */}
                    <div className="flex items-center gap-3">
                      {/* Download CSV */}
                      <a
                        href={`/api/runs/${r.id}/csv`}
                        download
                        onClick={(e) => e.stopPropagation()}
                        className="flex items-center gap-1 rounded-md border border-white/10 bg-white/5 px-2.5 py-1 text-xs text-white/70 hover:bg-white/10 hover:text-white transition-colors"
                        title="Download original CSV"
                      >
                        <Download size={12} />
                        <span>CSV</span>
                      </a>

                      {/* Re-run model */}
                      <button
                        type="button"
                        onClick={(e) => handleRepredict(e, r.id)}
                        disabled={actionLoadingId === r.id}
                        className="flex items-center gap-1 rounded-md border border-white/10 bg-white/5 px-2.5 py-1 text-xs text-white/70 hover:bg-white/10 hover:text-white transition-colors"
                        title="Re-run classifier model on saved CSV"
                      >
                        <RefreshCw size={12} className={actionLoadingId === r.id ? 'animate-spin' : ''} />
                        <span>Re-run</span>
                      </button>

                      <ChevronRight size={16} className="text-text-tertiary group-hover:text-white transition-colors" />
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </div>
        </div>
      </main>
    </div>
  )
}
