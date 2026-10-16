import React from 'react'
import { Button, ButtonGroup } from '@figma/astraui'
import { AnalysisResult } from '../api/client'
import { AlertTriangle, CheckCircle2, XCircle, FileVideo, Info } from 'lucide-react'

interface SetSummaryScreenProps {
  result: AnalysisResult
  onTryAgain: () => void
}

const CLASS_THEMES: Record<string, { label: string; bg: string; text: string; dot: string }> = {
  good: {
    label: 'Good Form',
    bg: 'rgba(0, 230, 118, 0.14)',
    text: 'var(--coach-green)',
    dot: 'var(--coach-green)',
  },
  elbow: {
    label: 'Elbow Flare',
    bg: 'rgba(255, 179, 0, 0.14)',
    text: 'var(--coach-amber)',
    dot: 'var(--coach-amber)',
  },
  hip_swing: {
    label: 'Hip Swing / Momentum',
    bg: 'rgba(255, 82, 82, 0.14)',
    text: 'var(--coach-red)',
    dot: 'var(--coach-red)',
  },
  spine_shoulder: {
    label: 'Spine / Shoulder Tilt',
    bg: 'rgba(156, 39, 176, 0.18)',
    text: '#ba68c8',
    dot: '#ba68c8',
  },
}

export default function SetSummaryScreen({ result, onTryAgain }: SetSummaryScreenProps) {
  const isFailed = result.status === 'failed'

  return (
    <div
      className="relative flex min-h-screen flex-col items-center justify-start p-6 pb-16"
      style={{
        background: 'radial-gradient(ellipse 80% 60% at 50% 20%, #151a24 0%, var(--coach-bg) 75%)',
        fontFamily: 'var(--coach-font)',
      }}
    >
      {/* Sample Data Banner */}
      {result.isSampleData && (
        <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-amber-500/40 bg-amber-500/10 px-3 py-1 text-xs font-semibold tracking-wide text-amber-400">
          <Info size={14} />
          <span>SAMPLE DATA</span>
        </div>
      )}

      {/* Main Container Card */}
      <div
        className="relative z-10 w-full max-w-2xl rounded-2xl p-6 sm:p-8 flex flex-col gap-6"
        style={{
          background: 'var(--coach-surface-elevated)',
          border: '1px solid var(--coach-border)',
          boxShadow: '0 32px 80px rgba(0,0,0,0.72), 0 0 0 1px rgba(255,255,255,0.04)',
        }}
      >
        {/* Header / Verdict */}
        <div className="flex flex-col items-center text-center gap-2">
          {isFailed ? (
            <>
              <div className="flex size-14 items-center justify-center rounded-full bg-red-500/10 text-red-400">
                <XCircle size={32} />
              </div>
              <h2 className="text-xl font-bold text-white">Analysis Failed</h2>
              <p className="text-sm text-red-300 max-w-md">
                {result.error || 'An unexpected error occurred while analyzing the video.'}
              </p>
            </>
          ) : (
            <>
              <div className="flex size-14 items-center justify-center rounded-full bg-emerald-500/10 text-emerald-400">
                <CheckCircle2 size={32} />
              </div>
              <h2 className="text-2xl font-bold text-white tracking-tight">Review Complete</h2>
              <div className="inline-flex items-center gap-1.5 text-xs text-white/50">
                <FileVideo size={14} />
                <span>{result.video_filename}</span>
                <span>•</span>
                <span>{result.summary?.n_rows ?? 0} reps detected</span>
              </div>
            </>
          )}
        </div>

        {/* Failed State Action */}
        {isFailed && (
          <div className="mt-4 flex justify-center">
            <div style={{ '--brand-primary': 'var(--coach-green)' } as React.CSSProperties}>
              <Button variant="primary" onClick={onTryAgain}>
                Try again
              </Button>
            </div>
          </div>
        )}

        {/* Successful State Content */}
        {!isFailed && (
          <>
            {/* Scope Note */}
            {result.scope_note && (
              <div className="rounded-xl border border-white/5 bg-white/[0.02] p-3 text-xs text-white/60">
                <span className="font-semibold text-white/80">Evaluation Scope: </span>
                {result.scope_note}
              </div>
            )}

            {/* Warnings list */}
            {result.warnings && result.warnings.length > 0 && (
              <div className="flex flex-col gap-2 rounded-xl border border-amber-500/20 bg-amber-500/5 p-4 text-xs text-amber-300">
                <div className="flex items-center gap-2 font-semibold text-amber-400">
                  <AlertTriangle size={15} />
                  <span>Quality Warnings</span>
                </div>
                <ul className="list-inside list-disc space-y-1 text-white/70">
                  {result.warnings.map((w, idx) => (
                    <li key={idx}>{w}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Predicted-class breakdown (counts and fractions) */}
            <div className="flex flex-col gap-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-white/40">
                Class Breakdown
              </h3>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                {Object.entries(result.summary?.class_counts ?? {}).map(([cls, count]) => {
                  const theme = CLASS_THEMES[cls] || {
                    label: cls,
                    bg: 'rgba(255,255,255,0.06)',
                    text: 'rgba(255,255,255,0.8)',
                    dot: '#ffffff',
                  }
                  const fraction = result.summary?.class_fractions?.[cls] ?? 0
                  const percentStr = (fraction * 100).toFixed(0) + '%'

                  return (
                    <div
                      key={cls}
                      className="flex flex-col rounded-xl p-3 border border-white/5"
                      style={{ background: theme.bg }}
                    >
                      <div className="flex items-center gap-1.5 text-xs font-medium" style={{ color: theme.text }}>
                        <span className="size-1.5 rounded-full" style={{ background: theme.dot }} />
                        <span className="truncate">{theme.label}</span>
                      </div>
                      <div className="mt-2 flex items-baseline justify-between">
                        <span className="text-xl font-bold text-white">{count}</span>
                        <span className="text-xs text-white/50">{percentStr}</span>
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>

            {/* Per-rep list */}
            <div className="flex flex-col gap-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-white/40">
                Per-Rep Analysis ({result.rows?.length ?? 0} Reps)
              </h3>
              <div className="max-h-72 overflow-y-auto rounded-xl border border-white/5 bg-black/20 divide-y divide-white/5">
                {result.rows?.map((row) => {
                  const theme = CLASS_THEMES[row.predicted_class] || {
                    label: row.predicted_class,
                    bg: 'rgba(255,255,255,0.1)',
                    text: 'rgba(255,255,255,0.8)',
                    dot: '#ffffff',
                  }
                  const confidencePct = Math.round((row.confidence ?? 0) * 100)
                  const times =
                    row.start_time_sec !== null && row.end_time_sec !== null
                      ? `${row.start_time_sec.toFixed(1)}s – ${row.end_time_sec.toFixed(1)}s`
                      : '—'

                  return (
                    <div
                      key={row.rep_number}
                      className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 p-3 text-xs hover:bg-white/[0.02]"
                    >
                      {/* Rep # & Arm */}
                      <div className="flex items-center gap-2 min-w-[100px]">
                        <span className="font-semibold text-white">Rep #{row.rep_number}</span>
                        <span className="rounded bg-white/10 px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-white/60">
                          {row.arm}
                        </span>
                      </div>

                      {/* Predicted Class Badge */}
                      <div className="flex items-center gap-1.5">
                        <span
                          className="rounded-full px-2.5 py-0.5 font-medium inline-flex items-center gap-1"
                          style={{ background: theme.bg, color: theme.text }}
                        >
                          <span className="size-1.5 rounded-full" style={{ background: theme.dot }} />
                          {theme.label}
                        </span>
                        {row.discard_reason && (
                          <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                            {row.discard_reason}
                          </span>
                        )}
                      </div>

                      {/* Model Confidence & Duration */}
                      <div className="flex items-center gap-4 text-white/50">
                        <span>
                          Model confidence:{' '}
                          <strong className="text-white/80 font-mono">{confidencePct}%</strong>
                        </span>
                        <span className="font-mono">{times}</span>
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>

            {/* Bottom Actions */}
            <div className="mt-2 flex w-full justify-between items-center pt-2 border-t border-white/5">
              <ButtonGroup>
                <Button variant="subtle" onClick={onTryAgain}>
                  Analyze Another Video
                </Button>
              </ButtonGroup>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
