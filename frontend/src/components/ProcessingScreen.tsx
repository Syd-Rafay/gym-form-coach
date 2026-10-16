import React, { useEffect, useState } from 'react'
import ProgressRing from './ProgressRing'
import { Check, Clock, FileVideo } from 'lucide-react'
import { ProcessingStage } from '../api/client'

interface ProcessingScreenProps {
  stage: ProcessingStage
  fileName: string
}

const STAGES: { id: ProcessingStage; label: string; description: string }[] = [
  { id: 'started', label: 'Started', description: 'Initializing session and loading classifier' },
  { id: 'extraction', label: 'Extraction', description: 'MediaPipe pose landmark tracking' },
  { id: 'filtering', label: 'Filtering', description: 'Rep cycle segmentation and filtering' },
  { id: 'predicting', label: 'Predicting', description: 'Running logistic regression form classifier' },
]

export default function ProcessingScreen({ stage, fileName }: ProcessingScreenProps) {
  const [elapsedSec, setElapsedSec] = useState(0)

  // Elapsed-time timer counter
  useEffect(() => {
    const timer = setInterval(() => {
      setElapsedSec((prev) => prev + 1)
    }, 1000)
    return () => clearInterval(timer)
  }, [])

  function formatTime(totalSeconds: number): string {
    const mins = Math.floor(totalSeconds / 60)
    const secs = totalSeconds % 60
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`
  }

  const currentIdx = STAGES.findIndex((s) => s.id === stage)

  return (
    <div
      className="flex min-h-screen flex-col items-center justify-center p-6"
      style={{
        background: 'var(--coach-bg)',
        fontFamily: 'var(--coach-font)',
      }}
    >
      <div
        className="relative z-10 w-full max-w-md rounded-2xl p-6 sm:p-8 flex flex-col items-center gap-6 text-center"
        style={{
          background: 'var(--coach-surface-elevated)',
          border: '1px solid var(--coach-border)',
          boxShadow: '0 32px 80px rgba(0,0,0,0.72), 0 0 0 1px rgba(255,255,255,0.04)',
        }}
      >
        {/* Spinner */}
        <div className="my-2">
          <ProgressRing isSpinning label={formatTime(elapsedSec)} />
        </div>

        {/* Title & Video file */}
        <div className="flex flex-col items-center gap-1">
          <h2 className="text-xl font-bold text-white tracking-tight">Analyzing Movement</h2>
          <div className="inline-flex items-center gap-1.5 text-xs text-white/50">
            <FileVideo size={14} />
            <span>{fileName}</span>
          </div>
        </div>

        {/* Notice text */}
        <p className="text-xs text-white/60 bg-white/5 border border-white/5 rounded-lg px-3 py-2 w-full">
          Analysis can take a few minutes
        </p>

        {/* Stage List (Stage-based, NOT percentage) */}
        <div className="w-full flex flex-col gap-2.5 text-left pt-2">
          {STAGES.map((s, idx) => {
            const isCompleted = currentIdx > idx
            const isCurrent = currentIdx === idx

            return (
              <div
                key={s.id}
                className="flex items-center gap-3 rounded-xl p-3 border transition-colors duration-200"
                style={{
                  background: isCurrent
                    ? 'rgba(0, 230, 118, 0.06)'
                    : isCompleted
                    ? 'rgba(255, 255, 255, 0.02)'
                    : 'transparent',
                  borderColor: isCurrent
                    ? 'rgba(0, 230, 118, 0.3)'
                    : 'rgba(255, 255, 255, 0.04)',
                }}
              >
                {/* Stage Status Icon */}
                <div
                  className="flex size-6 items-center justify-center rounded-full shrink-0 text-xs font-semibold"
                  style={{
                    background: isCompleted
                      ? 'var(--coach-green)'
                      : isCurrent
                      ? 'rgba(0, 230, 118, 0.2)'
                      : 'rgba(255, 255, 255, 0.05)',
                    color: isCompleted
                      ? '#051a0a'
                      : isCurrent
                      ? 'var(--coach-green)'
                      : 'rgba(255, 255, 255, 0.3)',
                  }}
                >
                  {isCompleted ? (
                    <Check size={14} strokeWidth={3} />
                  ) : isCurrent ? (
                    <span className="size-2 rounded-full bg-emerald-400 animate-ping" />
                  ) : (
                    <span>{idx + 1}</span>
                  )}
                </div>

                {/* Stage Info */}
                <div className="flex flex-col min-w-0">
                  <span
                    className="text-xs font-semibold uppercase tracking-wider"
                    style={{
                      color: isCurrent
                        ? 'var(--coach-green)'
                        : isCompleted
                        ? 'rgba(255, 255, 255, 0.85)'
                        : 'rgba(255, 255, 255, 0.35)',
                    }}
                  >
                    {s.label}
                  </span>
                  <span className="text-[11px] text-white/40 truncate">{s.description}</span>
                </div>
              </div>
            )
          })}
        </div>

        {/* Elapsed Time Footer */}
        <div className="inline-flex items-center gap-1.5 text-xs text-white/40 pt-1">
          <Clock size={13} />
          <span>Elapsed: {formatTime(elapsedSec)}</span>
        </div>
      </div>
    </div>
  )
}
