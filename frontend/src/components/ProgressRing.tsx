import React from 'react'

interface ProgressRingProps {
  progress?: number // 0 to 1
  holdSeconds?: number
  isSpinning?: boolean
  label?: string
  size?: number
}

export default function ProgressRing({
  progress = 0,
  holdSeconds = 0,
  isSpinning = false,
  label,
  size,
}: ProgressRingProps) {
  const SIZE = size || (holdSeconds > 0 ? 80 : 88)
  const STROKE = holdSeconds > 0 ? 3 : 4
  const R = (SIZE - STROKE * 2) / 2
  const CIRCUMFERENCE = 2 * Math.PI * R

  const clampedProgress = Math.min(1, Math.max(0, progress))
  const dashOffset = isSpinning
    ? CIRCUMFERENCE * 0.75
    : CIRCUMFERENCE * (1 - clampedProgress)

  const isDone = clampedProgress >= 1
  const secondsLeft = Math.ceil(holdSeconds * (1 - clampedProgress))

  return (
    <div
      className="relative flex items-center justify-center shrink-0"
      style={{ width: SIZE, height: SIZE }}
    >
      <svg
        width={SIZE}
        height={SIZE}
        className={isSpinning ? 'animate-spin' : ''}
        style={{
          transform: isSpinning ? undefined : 'rotate(-90deg)',
          animationDuration: isSpinning ? '1.2s' : undefined,
        }}
      >
        {/* Track */}
        <circle
          cx={SIZE / 2}
          cy={SIZE / 2}
          r={R}
          fill="none"
          stroke="var(--coach-ring-track)"
          strokeWidth={STROKE}
        />
        {/* Fill arc */}
        <circle
          cx={SIZE / 2}
          cy={SIZE / 2}
          r={R}
          fill="none"
          stroke="var(--coach-ring-fill)"
          strokeWidth={STROKE}
          strokeLinecap="round"
          strokeDasharray={CIRCUMFERENCE}
          strokeDashoffset={dashOffset}
          style={{ transition: isSpinning ? undefined : 'stroke-dashoffset 0.15s linear' }}
        />
      </svg>

      {/* Center label */}
      <div
        className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none select-none"
        style={{ fontFamily: 'var(--coach-font)' }}
      >
        {label ? (
          <span
            style={{
              fontSize: '12px',
              fontWeight: 600,
              color: 'var(--coach-text-secondary)',
            }}
          >
            {label}
          </span>
        ) : holdSeconds > 0 ? (
          isDone ? (
            <span
              style={{
                fontSize: '20px',
                color: 'var(--coach-green)',
                fontWeight: 700,
                lineHeight: 1,
              }}
            >
              ✓
            </span>
          ) : (
            <>
              <span
                style={{
                  fontSize: '15px',
                  fontWeight: 600,
                  color: '#ffffff',
                  lineHeight: 1,
                }}
              >
                {secondsLeft}s
              </span>
              <span
                style={{
                  fontSize: '10px',
                  fontWeight: 500,
                  color: 'rgba(255,255,255,0.5)',
                  lineHeight: 1,
                  marginTop: '2px',
                }}
              >
                hold
              </span>
            </>
          )
        ) : (
          <div
            className="w-2.5 h-2.5 rounded-full"
            style={{ background: 'var(--coach-green)' }}
          />
        )}
      </div>
    </div>
  )
}
