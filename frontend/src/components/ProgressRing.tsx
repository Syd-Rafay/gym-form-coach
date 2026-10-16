interface ProgressRingProps {
  progress?: number // 0 to 1
  holdSeconds?: number
  isSpinning?: boolean
  label?: string
}

const SIZE = 88
const STROKE = 4
const R = (SIZE - STROKE * 2) / 2
const CIRCUMFERENCE = 2 * Math.PI * R

export default function ProgressRing({
  progress = 0,
  holdSeconds = 0,
  isSpinning = false,
  label,
}: ProgressRingProps) {
  const dashOffset = isSpinning
    ? CIRCUMFERENCE * 0.75
    : CIRCUMFERENCE * (1 - Math.min(1, Math.max(0, progress)))

  return (
    <div
      className="relative flex items-center justify-center"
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
          style={{ transition: 'stroke-dashoffset 0.2s ease-out' }}
        />
      </svg>

      {/* Center label */}
      <div
        className="absolute inset-0 flex flex-col items-center justify-center"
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
          <span
            style={{
              fontSize: '14px',
              fontWeight: 600,
              color: '#ffffff',
            }}
          >
            {holdSeconds}s
          </span>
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
