import React, { useState, useEffect, useCallback } from 'react'
import { IconButton } from '@figma/astraui'
import { X, Lightbulb, ArrowLeft, CheckCircle2, Camera, VideoOff } from 'lucide-react'
import BodyOutlineOverlay from './BodyOutlineOverlay'
import ProgressRing from './ProgressRing'
import { useWebcam } from '../hooks/useWebcam'

type CalibrationState = 'too-far' | 'too-close' | 'misaligned' | 'aligned' | 'ready'

const STATE_CONFIG: Record<
  CalibrationState,
  { message: string; isAligned: boolean }
> = {
  'too-far':   { message: 'Step back until your full body is visible', isAligned: false },
  'too-close': { message: 'Move closer to the camera',                 isAligned: false },
  'misaligned':{ message: 'Face the camera directly',                  isAligned: false },
  'aligned':   { message: 'Perfect — hold still',                      isAligned: true  },
  'ready':     { message: 'Calibration confirmed!',                    isAligned: true  },
}

const DEMO_SEQUENCE: CalibrationState[] = [
  'too-far', 'too-close', 'misaligned', 'aligned', 'ready',
]

const HOLD_DURATION_MS = 2000

interface CalibrationScreenProps {
  onBack: () => void
}

export default function CalibrationScreen({ onBack }: CalibrationScreenProps) {
  const [stateIndex, setStateIndex] = useState(0)
  const [holdProgress, setHoldProgress] = useState(0)
  const [tipDismissed, setTipDismissed] = useState(false)

  // Live browser webcam hook
  const { videoRef, isActive: isCameraActive, error: cameraError, toggle: toggleCamera } = useWebcam(true)

  const calibState = DEMO_SEQUENCE[stateIndex]
  const { message, isAligned } = STATE_CONFIG[calibState]

  // Cycle through demo states
  useEffect(() => {
    if (isAligned) return // aligned state is held until progress completes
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
      const t = setTimeout(() => {
        setHoldProgress(1)
        setStateIndex(4) // 'ready'
      }, 500)
      return () => clearTimeout(t)
    }
    const interval = 50
    const step = interval / HOLD_DURATION_MS
    const t = setTimeout(() => setHoldProgress(p => Math.min(p + step, 1)), interval)
    return () => clearTimeout(t)
  }, [isAligned, holdProgress])

  const handleDismissTip = useCallback(() => setTipDismissed(true), [])

  const statusBg = isAligned
    ? 'var(--coach-status-bg-aligned, rgba(0, 230, 118, 0.18))'
    : 'var(--coach-status-bg-adjusting, rgba(255, 179, 0, 0.18))'
  const statusBorder = isAligned
    ? 'var(--coach-status-border-aligned, rgba(0, 230, 118, 0.45))'
    : 'var(--coach-status-border-adjusting, rgba(255, 179, 0, 0.45))'
  const statusDot = isAligned ? 'var(--coach-green)' : 'var(--coach-amber)'

  return (
    <div
      className="relative w-screen h-screen overflow-hidden select-none"
      style={{ background: 'var(--coach-bg)', fontFamily: 'var(--coach-font)' }}
    >
      {/* ── Background Video / Camera Layer ── */}
      <div className="absolute inset-0 z-0 overflow-hidden bg-black">
        {/* Live Video Element */}
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className={`absolute inset-0 w-full h-full object-cover transition-opacity duration-700 ${
            isCameraActive ? 'opacity-100' : 'opacity-0'
          }`}
          style={{ transform: 'scaleX(-1)' }}
        />

        {/* Fallback gradient if camera is disabled or denied */}
        {!isCameraActive && (
          <div
            className="absolute inset-0"
            style={{
              background:
                'radial-gradient(ellipse 70% 80% at 50% 45%, #1a1a2a 0%, #0d0d14 55%, #060609 100%)',
            }}
          />
        )}

        {/* Dark contrast scrim over camera feed for high UI legibility */}
        {isCameraActive && (
          <div className="absolute inset-0 bg-black/35 pointer-events-none" />
        )}

        {/* Lens vignette */}
        <div
          className="absolute inset-0 pointer-events-none"
          style={{
            background:
              'radial-gradient(ellipse 90% 90% at 50% 50%, transparent 40%, rgba(0,0,0,0.7) 100%)',
          }}
        />

        {/* Framing Grid lines */}
        <div
          className="absolute left-0 right-0 pointer-events-none"
          style={{
            top: '50%',
            height: 'var(--coach-line-width, 1px)',
            background: 'var(--coach-line-color, rgba(255, 255, 255, 0.08))',
          }}
        />
        <div
          className="absolute top-0 bottom-0 pointer-events-none"
          style={{
            left: '50%',
            width: 'var(--coach-line-width, 1px)',
            background: 'var(--coach-line-color, rgba(255, 255, 255, 0.08))',
          }}
        />
        {[33.33, 66.66].map(pct => (
          <div
            key={`h${pct}`}
            className="absolute left-0 right-0 pointer-events-none"
            style={{
              top: `${pct}%`,
              height: 'var(--coach-line-width, 1px)',
              background: 'var(--coach-line-color, rgba(255, 255, 255, 0.08))',
            }}
          />
        ))}
        {[33.33, 66.66].map(pct => (
          <div
            key={`v${pct}`}
            className="absolute top-0 bottom-0 pointer-events-none"
            style={{
              left: `${pct}%`,
              width: 'var(--coach-line-width, 1px)',
              background: 'var(--coach-line-color, rgba(255, 255, 255, 0.08))',
            }}
          />
        ))}
      </div>

      {/* ── Body outline overlay ── */}
      <BodyOutlineOverlay aligned={isAligned} />

      {/* ── Top navigation bar ── */}
      <div className="absolute top-0 left-0 right-0 z-30 flex items-center justify-between p-6">
        <button
          onClick={onBack}
          className="flex items-center gap-2 rounded-full border border-white/10 bg-black/50 px-4 py-2 text-sm font-medium text-white/80 backdrop-blur-md transition-colors hover:bg-white/10 hover:text-white"
        >
          <ArrowLeft size={16} strokeWidth={1.5} />
          <span>Back to App</span>
        </button>

        {/* Camera Status & Toggle pill */}
        <div className="flex items-center gap-3">
          <button
            onClick={toggleCamera}
            className="flex items-center gap-2 rounded-full border border-white/10 bg-black/50 px-3.5 py-1.5 text-xs font-medium text-white/80 backdrop-blur-md transition-colors hover:bg-white/10"
            title={isCameraActive ? 'Click to turn off camera' : 'Click to enable live camera'}
          >
            {isCameraActive ? (
              <>
                <Camera size={14} className="text-[var(--coach-green)]" />
                <span className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-[var(--coach-green)] animate-pulse" />
                  Live Webcam Active
                </span>
              </>
            ) : (
              <>
                <VideoOff size={14} className="text-[var(--coach-amber)]" />
                <span>Camera Off (Click to Enable)</span>
              </>
            )}
          </button>

          <span className="hidden sm:inline text-xs font-semibold tracking-widest text-white/40 uppercase">
            Setup v5 Calibration
          </span>
          <span className="rounded-full bg-amber-500/10 border border-amber-500/30 px-2.5 py-0.5 text-xs text-amber-400 font-semibold">
            Simulated preview
          </span>
        </div>
      </div>

      {/* ── Status pill — top center ── */}
      <div className="absolute top-0 left-0 right-0 z-20 flex justify-center pt-20 pointer-events-none">
        <div
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full backdrop-blur-md transition-all duration-300"
          style={{
            background: statusBg,
            border: `1px solid ${statusBorder}`,
          }}
        >
          <span
            className="w-2 h-2 rounded-full shrink-0"
            style={{
              background: statusDot,
              boxShadow: `0 0 8px ${statusDot}`,
            }}
          />
          <span className="text-sm font-medium text-white tracking-wide">
            {message}
          </span>
        </div>
      </div>

      {/* ── Camera error alert banner (if permission denied) ── */}
      {cameraError && !isCameraActive && (
        <div className="absolute top-36 left-0 right-0 z-20 flex justify-center pointer-events-none">
          <div className="rounded-xl border border-[var(--coach-amber)]/40 bg-black/70 backdrop-blur-md px-4 py-2 text-xs text-[var(--coach-amber)] flex items-center gap-2 shadow-lg">
            <VideoOff size={14} />
            <span>{cameraError} — Running in simulated guide mode.</span>
          </div>
        </div>
      )}

      {/* ── Bottom cluster: tip card + progress ring ── */}
      <div
        className="absolute left-0 right-0 z-20 flex flex-col items-center"
        style={{ bottom: '48px', gap: '20px' }}
      >
        {/* Tip card */}
        {!tipDismissed && (
          <div
            className="flex items-center gap-3 rounded-2xl px-4 py-3 backdrop-blur-md max-w-sm"
            style={{
              background: 'var(--coach-card-bg, rgba(0, 0, 0, 0.65))',
              border: '1px solid var(--coach-card-border, rgba(255, 255, 255, 0.12))',
            }}
          >
            <Lightbulb
              size={16}
              className="text-[var(--coach-amber)] shrink-0"
              strokeWidth={1.5}
            />
            <span className="text-xs text-white/80 flex-1 leading-relaxed">
              Step back until your head and ankles fit comfortably inside the outline.
            </span>
            <IconButton
              onClick={handleDismissTip}
              aria-label="Dismiss tip"
              style={{
                flexShrink: 0,
                color: 'rgba(255,255,255,0.4)',
                background: 'transparent',
              }}
            >
              <X size={14} strokeWidth={1.5} />
            </IconButton>
          </div>
        )}

        {/* Progress ring & action */}
        <div className="flex flex-col items-center gap-2">
          <ProgressRing progress={holdProgress} holdSeconds={HOLD_DURATION_MS / 1000} />
          {calibState === 'ready' ? (
            <button
              onClick={onBack}
              className="mt-2 flex items-center gap-2 rounded-full bg-[var(--coach-green)] px-5 py-2 text-sm font-semibold text-black transition-transform hover:scale-105 active:scale-95 shadow-lg shadow-[var(--coach-green)]/20 cursor-pointer"
            >
              <CheckCircle2 size={16} />
              <span>Continue to Workout</span>
            </button>
          ) : (
            <span className="text-xs font-semibold tracking-wider text-white/40 uppercase">
              {isAligned ? 'Holding stance' : 'Adjust position'}
            </span>
          )}
        </div>
      </div>
    </div>
  )
}
