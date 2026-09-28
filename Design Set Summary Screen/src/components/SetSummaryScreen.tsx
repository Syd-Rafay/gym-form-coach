import { Button, ButtonGroup } from '@figma/astraui'

interface SetSummaryScreenProps {
  repsDone: number
  repsTarget: number
  goodReps: number
  flawedReps: number
  durationSeconds: number
  onContinue: () => void
  onEndSession: () => void
}

export default function SetSummaryScreen({
  repsDone,
  repsTarget,
  goodReps,
  flawedReps,
  durationSeconds,
  onContinue,
  onEndSession,
}: SetSummaryScreenProps) {
  const duration = durationSeconds.toFixed(1)

  return (
    /* Full-screen frozen camera feed simulation: deep black base + subtle
       radial vignette to evoke a paused low-light camera frame */
    <div
      className="relative flex min-h-screen items-center justify-center"
      style={{
        background:
          'radial-gradient(ellipse 80% 60% at 50% 40%, #1a1f1a 0%, var(--coach-bg) 70%)',
        fontFamily: 'var(--coach-font)',
      }}
    >
      {/* Faint pose-skeleton suggestion — thin horizontal scan line to hint
          at a frozen video frame without requiring a real camera feed */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 opacity-[0.04]"
        style={{
          backgroundImage:
            'repeating-linear-gradient(0deg, transparent, transparent 3px, rgba(255,255,255,0.5) 3px, rgba(255,255,255,0.5) 4px)',
          backgroundSize: '100% 8px',
        }}
      />

      {/* Summary card
          Not using AstraUI <Modal>: Modal's built-in modal-scrim backdrop
          renders as a solid overlay, blocking the camera-feed background.
          Custom card preserves the camera-feed-as-background visual intent. */}
      <div
        className="relative z-10 mx-4 w-full max-w-sm rounded-2xl px-8 py-10 flex flex-col items-center gap-8"
        style={{
          background: 'var(--coach-surface-elevated)',
          border: '1px solid var(--coach-border)',
          boxShadow: '0 32px 80px rgba(0,0,0,0.72), 0 0 0 1px rgba(255,255,255,0.04)',
        }}
      >
        {/* Completion headline */}
        <div className="flex flex-col items-center gap-1">
          <p
            className="text-caption tracking-widest"
            style={{ color: 'rgba(255,255,255,0.45)', letterSpacing: '0.18em' }}
          >
            SET COMPLETE
          </p>

          {/* Large sport-display rep count — 68px exceeds AstraUI's text-title
              (24px max); justified as a sport-display numeral outside UI text scale */}
          <p
            style={{
              fontSize: 'var(--coach-rep-display-size)',
              fontWeight: 'var(--coach-rep-display-weight)',
              lineHeight: 'var(--coach-rep-display-lh)',
              fontFamily: 'var(--coach-font)',
              color: '#ffffff',
              letterSpacing: '-0.02em',
            }}
          >
            {repsDone}
            <span style={{ color: 'rgba(255,255,255,0.25)', fontWeight: 400 }}>
              {' '}/ {repsTarget}
            </span>
          </p>

          <p
            className="text-label-sm"
            style={{ color: 'rgba(255,255,255,0.35)', marginTop: 2 }}
          >
            REPS
          </p>
        </div>

        {/* Quality breakdown */}
        <div className="flex flex-col items-center gap-3">
          <p className="text-label-sm" style={{ color: 'rgba(255,255,255,0.4)' }}>
            Rep quality
          </p>
          <div className="flex gap-3">
            {/* GOOD pill — using --coach-green per design system */}
            <span
              className="text-label-sm font-semibold rounded-full px-4 py-1.5 flex items-center gap-1.5"
              style={{
                background: 'var(--coach-green)',
                color: '#051a0a',
              }}
            >
              <span
                style={{
                  width: 6,
                  height: 6,
                  borderRadius: '50%',
                  background: 'rgba(0,0,0,0.3)',
                  display: 'inline-block',
                  flexShrink: 0,
                }}
              />
              GOOD &nbsp;{goodReps}
            </span>

            {/* FLAWED pill — using --coach-amber per design system */}
            <span
              className="text-label-sm font-semibold rounded-full px-4 py-1.5 flex items-center gap-1.5"
              style={{
                background: 'var(--coach-amber)',
                color: '#1a0f00',
              }}
            >
              <span
                style={{
                  width: 6,
                  height: 6,
                  borderRadius: '50%',
                  background: 'rgba(0,0,0,0.2)',
                  display: 'inline-block',
                  flexShrink: 0,
                }}
              />
              FLAWED &nbsp;{flawedReps}
            </span>
          </div>
        </div>

        {/* Duration */}
        <div className="flex flex-col items-center gap-1">
          <p className="text-label-sm" style={{ color: 'rgba(255,255,255,0.35)' }}>
            Set duration
          </p>
          <p className="text-heading" style={{ color: 'rgba(255,255,255,0.7)' }}>
            {duration}s
          </p>
        </div>

        {/* Divider */}
        <div
          className="w-full"
          style={{ height: 1, background: 'var(--coach-border)' }}
          aria-hidden="true"
        />

        {/* Actions */}
        <div className="w-full flex flex-col gap-3">
          {/* Continue — AstraUI primary variant with --brand-primary overridden
              to --coach-green via CSS cascade on a scoping wrapper */}
          <div
            style={
              {
                '--brand-primary': 'var(--coach-green)',
                '--brand-secondary': 'var(--coach-green-hover)',
                '--on-brand': '#051a0a',
              } as React.CSSProperties
            }
          >
            <ButtonGroup align="justify">
              <Button variant="primary" onClick={onContinue}>
                Continue
              </Button>
            </ButtonGroup>
          </div>

          {/* End Session — AstraUI neutral, naturally muted */}
          <ButtonGroup align="justify">
            <Button variant="subtle" onClick={onEndSession}>
              End Session
            </Button>
          </ButtonGroup>
        </div>
      </div>
    </div>
  )
}
