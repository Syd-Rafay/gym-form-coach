interface ProgressRingProps {
  progress: number  // 0 to 1
  holdSeconds: number
}

const SIZE = 80
const STROKE = 3
const R = (SIZE - STROKE * 2) / 2
const CIRCUMFERENCE = 2 * Math.PI * R

export default function ProgressRing({ progress, holdSeconds }: ProgressRingProps) {
  const dashOffset = CIRCUMFERENCE * (1 - progress)
  const isDone = progress >= 1
  const secondsLeft = Math.ceil(holdSeconds * (1 - progress))

  return (
    <div
      className="relative flex items-center justify-center"
      style={{ width: SIZE, height: SIZE }}
    >
      <svg width={SIZE} height={SIZE} style={{ transform: 'rotate(-90deg)' }}>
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
          style={{ transition: 'stroke-dashoffset 0.1s linear' }}
        />
      </svg>

      {/* Center label */}
      <div
        className="absolute inset-0 flex flex-col items-center justify-center"
        style={{ fontFamily: 'var(--font-sans)' }}
      >
        {isDone ? (
          <span
            style={{
              fontSize: '20px',
              color: 'var(--coach-green)',
              fontWeight: 'var(--weight-semibold)',
              lineHeight: 1,
            }}
          >
            ✓
          </span>
        ) : (
          <>
            <span
              style={{
                fontSize: 'var(--text-label)',
                fontWeight: 'var(--weight-semibold)',
                color: '#ffffff',
                lineHeight: 1,
              }}
            >
              {secondsLeft}s
            </span>
            <span
              style={{
                fontSize: '10px',
                fontWeight: 'var(--weight-medium)',
                color: 'rgba(255,255,255,0.5)',
                lineHeight: 1,
                marginTop: '2px',
              }}
            >
              hold
            </span>
          </>
        )}
      </div>
    </div>
  )
}
