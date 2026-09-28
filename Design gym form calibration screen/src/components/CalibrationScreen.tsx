import { useState, useEffect, useCallback } from 'react'
import { IconButton } from '@figma/astraui'
import { X, Lightbulb } from 'lucide-react'
import BodyOutlineOverlay from './BodyOutlineOverlay'
import ProgressRing from './ProgressRing'

type CalibrationState = 'too-far' | 'too-close' | 'misaligned' | 'aligned' | 'ready'

const STATE_CONFIG: Record<
  CalibrationState,
  { message: string; isAligned: boolean }
> = {
  'too-far':   { message: 'Step back until your full body is visible', isAligned: false },
  'too-close': { message: 'Move closer to the camera',                 isAligned: false },
  'misaligned':{ message: 'Face the camera directly',                  isAligned: false },
  'aligned':   { message: 'Perfect — hold still',                      isAligned: true  },
  'ready':     { message: 'Perfect — hold still',                      isAligned: true  },
}

const DEMO_SEQUENCE: CalibrationState[] = [
  'too-far', 'too-close', 'misaligned', 'aligned', 'ready',
]

const HOLD_DURATION_MS = 2000

export default function CalibrationScreen() {
  const [stateIndex, setStateIndex] = useState(0)
  const [holdProgress, setHoldProgress] = useState(0)
  const [tipDismissed, setTipDismissed] = useState(false)

  const calibState = DEMO_SEQUENCE[stateIndex]
  const { message, isAligned } = STATE_CONFIG[calibState]

  // Cycle through demo states
  useEffect(() => {
    if (isAligned) return  // aligned state is held until progress completes
    const timer = setTimeout(() => {
      setStateIndex(i => (i + 1) % DEMO_SEQUENCE.length)
    }, 2500)
    return () => clearTimeout(timer)
  }, [stateIndex, isAligned])

  // Progress ring: counts up while aligned
  useEffect(() => {
    if (!isAligned) {
      setHoldProgress(0)
      return
    }
    if (holdProgress >= 1) {
      // Complete — advance to next demo state after a pause
      const t = setTimeout(() => {
        setHoldProgress(0)
        setStateIndex(0)
      }, 1200)
      return () => clearTimeout(t)
    }
    const interval = 50
    const step = interval / HOLD_DURATION_MS
    const t = setTimeout(() => setHoldProgress(p => Math.min(p + step, 1)), interval)
    return () => clearTimeout(t)
  }, [isAligned, holdProgress])

  const handleDismissTip = useCallback(() => setTipDismissed(true), [])

  const statusBg = isAligned
    ? 'var(--coach-status-bg-aligned)'
    : 'var(--coach-status-bg-adjusting)'
  const statusBorder = isAligned
    ? 'var(--coach-status-border-aligned)'
    : 'var(--coach-status-border-adjusting)'
  const statusDot = isAligned ? 'var(--coach-green)' : 'var(--coach-amber)'

  return (
    <div
      className="relative w-screen h-screen overflow-hidden"
      style={{ background: 'var(--coach-bg)', fontFamily: 'var(--font-sans)' }}
    >
      {/* ── Simulated camera feed ── */}
      <div className="absolute inset-0 z-0">
        {/* Depth gradient — mimics a real camera view with a lit subject */}
        <div
          className="absolute inset-0"
          style={{
            background:
              'radial-gradient(ellipse 70% 80% at 50% 45%, #1a1a2a 0%, #0d0d14 55%, #060609 100%)',
          }}
        />
        {/* Subtle film grain / noise texture via SVG filter */}
        <svg className="absolute inset-0 w-full h-full" style={{ opacity: 0.04 }}>
          <filter id="noise">
            <feTurbulence type="fractalNoise" baseFrequency="0.85" numOctaves="4" stitchTiles="stitch" />
            <feColorMatrix type="saturate" values="0" />
          </filter>
          <rect width="100%" height="100%" filter="url(#noise)" />
        </svg>
        {/* Lens vignette */}
        <div
          className="absolute inset-0"
          style={{
            background:
              'radial-gradient(ellipse 90% 90% at 50% 50%, transparent 40%, rgba(0,0,0,0.7) 100%)',
          }}
        />
        {/* Horizontal scan line — very subtle */}
        <div
          className="absolute left-0 right-0"
          style={{
            top: '50%',
            height: 'var(--coach-line-width)',
            background: 'var(--coach-line-color)',
          }}
        />
        <div
          className="absolute top-0 bottom-0"
          style={{
            left: '50%',
            width: 'var(--coach-line-width)',
            background: 'var(--coach-line-color)',
          }}
        />
        {/* Rule-of-thirds grid lines */}
        {[33.33, 66.66].map(pct => (
          <div key={`h${pct}`} className="absolute left-0 right-0" style={{ top: `${pct}%`, height: 'var(--coach-line-width)', background: 'var(--coach-line-color)' }} />
        ))}
        {[33.33, 66.66].map(pct => (
          <div key={`v${pct}`} className="absolute top-0 bottom-0" style={{ left: `${pct}%`, width: 'var(--coach-line-width)', background: 'var(--coach-line-color)' }} />
        ))}
      </div>

      {/* ── Body outline overlay ── */}
      <BodyOutlineOverlay aligned={isAligned} />

      {/* ── Status text — top center ── */}
      <div className="absolute top-0 left-0 right-0 z-20 flex justify-center" style={{ paddingTop: 'var(--space-4xl)' }}>
        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 'var(--space-md)',
            background: statusBg,
            border: `var(--coach-line-width) solid ${statusBorder}`,
            borderRadius: 'var(--radius-full)',
            padding: 'var(--space-md) var(--space-xl)',
            backdropFilter: 'blur(12px)',
            transition: 'background 0.4s ease, border-color 0.4s ease',
          }}
        >
          {/* State dot */}
          <span
            style={{
              width: 6,
              height: 6,
              borderRadius: '50%',
              background: statusDot,
              display: 'inline-block',
              flexShrink: 0,
              boxShadow: `0 0 6px ${statusDot}`,
              transition: 'background 0.4s ease, box-shadow 0.4s ease',
            }}
          />
          <span
            style={{
              fontSize: 'var(--text-label-sm)',
              fontWeight: 'var(--weight-medium)',
              color: 'var(--coach-status-text)',
              letterSpacing: '0.01em',
              whiteSpace: 'nowrap',
            }}
          >
            {message}
          </span>
        </div>
      </div>

      {/* ── "GYM FORM COACH" wordmark — top left corner ── */}
      <div
        className="absolute z-20"
        style={{
          top: 'var(--space-2xl)',
          left: 'var(--space-2xl)',
          display: 'flex',
          alignItems: 'center',
          gap: 'var(--space-md)',
        }}
      >
        <span
          style={{
            fontSize: 'var(--text-caption)',
            fontWeight: 'var(--weight-semibold)',
            color: 'rgba(255,255,255,0.3)',
            letterSpacing: '0.14em',
            textTransform: 'uppercase',
          }}
        >
          Gym Form Coach
        </span>
      </div>

      {/* ── SETUP label — top right ── */}
      <div
        className="absolute z-20"
        style={{
          top: 'var(--space-2xl)',
          right: 'var(--space-2xl)',
        }}
      >
        <span
          style={{
            fontSize: 'var(--text-caption)',
            fontWeight: 'var(--weight-medium)',
            color: 'rgba(255,255,255,0.25)',
            letterSpacing: '0.12em',
            textTransform: 'uppercase',
          }}
        >
          Camera Setup
        </span>
      </div>

      {/* ── Bottom cluster: tip card + progress ring ── */}
      <div
        className="absolute left-0 right-0 z-20 flex flex-col items-center"
        style={{ bottom: 'var(--space-4xl)', gap: 'var(--space-2xl)' }}
      >
        {/* Tip card */}
        {!tipDismissed && (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 'var(--space-lg)',
              background: 'var(--coach-card-bg)',
              border: `var(--coach-line-width) solid var(--coach-card-border)`,
              borderRadius: 'var(--radius-lg)',
              padding: `var(--space-md) var(--space-md) var(--space-md) var(--space-xl)`,
              backdropFilter: 'blur(16px)',
              maxWidth: 360,
            }}
          >
            <Lightbulb
              size={14}
              color="var(--coach-amber)"
              strokeWidth={1.5}
              style={{ flexShrink: 0 }}
            />
            <span
              style={{
                fontSize: 'var(--text-label-sm)',
                fontWeight: 'var(--weight-medium)',
                color: 'var(--coach-card-text)',
                flex: 1,
              }}
            >
              Face the camera directly for best tracking
            </span>
            {/* using <IconButton> from AstraUI for the dismiss action */}
            <IconButton
              onClick={handleDismissTip}
              aria-label="Dismiss tip"
              style={{
                flexShrink: 0,
                color: 'rgba(255,255,255,0.35)',
                background: 'transparent',
              }}
            >
              <X size={14} strokeWidth={1.5} />
            </IconButton>
          </div>
        )}

        {/* Progress ring */}
        <div className="flex flex-col items-center" style={{ gap: 'var(--space-sm)' }}>
          <ProgressRing progress={holdProgress} holdSeconds={HOLD_DURATION_MS / 1000} />
          {!isAligned && (
            <span
              style={{
                fontSize: 'var(--text-caption)',
                fontWeight: 'var(--weight-medium)',
                color: 'rgba(255,255,255,0.3)',
                letterSpacing: '0.06em',
                textTransform: 'uppercase',
              }}
            >
              Adjust position
            </span>
          )}
        </div>
      </div>
    </div>
  )
}
