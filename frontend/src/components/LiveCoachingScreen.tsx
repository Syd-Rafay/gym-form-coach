import React, { useState, useCallback } from 'react'
import { ArrowLeft, Camera, VideoOff } from 'lucide-react'
import { useWebcam } from '../hooks/useWebcam'

const TOTAL_REPS = 10
const INITIAL_REPS = 4

type FormStatus = 'GOOD FORM' | 'TOO FAST' | 'ELBOW FLARE'

const STATUS_CONFIG: Record<
  FormStatus,
  { color: string; bg: string; border: string; icon: string }
> = {
  'GOOD FORM': {
    color: 'text-[var(--coach-green)]',
    bg: 'bg-[var(--coach-green)]/15',
    border: 'border-[var(--coach-green)]/40',
    icon: '●',
  },
  'TOO FAST': {
    color: 'text-[var(--coach-amber)]',
    bg: 'bg-[var(--coach-amber)]/15',
    border: 'border-[var(--coach-amber)]/40',
    icon: '▲',
  },
  'ELBOW FLARE': {
    color: 'text-[var(--coach-amber)]',
    bg: 'bg-[var(--coach-amber)]/15',
    border: 'border-[var(--coach-amber)]/40',
    icon: '▲',
  },
}

// Skeleton joints in SVG viewBox coordinates (390 × 844)
const JOINTS = {
  shoulder: { x: 248, y: 282 },
  elbow:    { x: 274, y: 432 },
  wrist:    { x: 224, y: 360 },
}

const BONES: [keyof typeof JOINTS, keyof typeof JOINTS][] = [
  ['shoulder', 'elbow'],
  ['elbow', 'wrist'],
]

function PauseIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
      <rect x="4" y="3" width="3.5" height="12" rx="1" fill="white" />
      <rect x="10.5" y="3" width="3.5" height="12" rx="1" fill="white" />
    </svg>
  )
}

function PlayIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
      <polygon points="5,2.5 15.5,9 5,15.5" fill="white" />
    </svg>
  )
}

function SwitchArmIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
      <path
        d="M3 6.5H17M17 6.5L13.5 3M17 6.5L13.5 10"
        stroke="white"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M17 13.5H3M3 13.5L6.5 10M3 13.5L6.5 17"
        stroke="white"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  )
}

function StopIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
      <rect x="3.5" y="3.5" width="11" height="11" rx="2" fill="#FF453A" />
    </svg>
  )
}

interface LiveCoachingScreenProps {
  onBack: () => void
  onFinish?: (repsCompleted: number) => void
}

export default function LiveCoachingScreen({ onBack, onFinish }: LiveCoachingScreenProps) {
  const [reps, setReps] = useState(INITIAL_REPS)
  const [formStatus, setFormStatus] = useState<FormStatus>('GOOD FORM')
  const [isPaused, setIsPaused] = useState(false)
  const [repAnimKey, setRepAnimKey] = useState(0)
  const [currentArm, setCurrentArm] = useState<'Right' | 'Left'>('Right')

  // Live browser webcam hook
  const { videoRef, isActive: isCameraActive, error: cameraError, toggle: toggleCamera } = useWebcam(true)

  const progress = reps / TOTAL_REPS
  const statusCfg = STATUS_CONFIG[formStatus]

  const handleRepTap = useCallback(() => {
    if (reps < TOTAL_REPS) {
      setReps(r => r + 1)
      setRepAnimKey(k => k + 1)
    }
  }, [reps])

  const cycleStatus = useCallback(() => {
    setFormStatus(s =>
      s === 'GOOD FORM' ? 'TOO FAST' : s === 'TOO FAST' ? 'ELBOW FLARE' : 'GOOD FORM'
    )
  }, [])

  const handleStop = useCallback(() => {
    if (onFinish) {
      onFinish(reps)
    } else {
      onBack()
    }
  }, [onFinish, onBack, reps])

  return (
    <div
      className="flex flex-col items-center justify-between h-screen w-screen overflow-hidden p-4 sm:p-6 select-none"
      style={{ background: 'var(--coach-bg)', fontFamily: 'var(--coach-font)' }}
    >
      {/* Top action bar */}
      <div className="w-full max-w-5xl mb-3 flex items-center justify-between shrink-0">
        <button
          onClick={onBack}
          className="flex items-center gap-1.5 text-xs font-medium text-white/70 hover:text-white transition-colors"
        >
          <ArrowLeft size={16} />
          <span>Exit Live Mode</span>
        </button>

        <span className="rounded-full bg-amber-500/10 border border-amber-500/30 px-2 py-0.5 text-[10px] uppercase tracking-wider text-amber-400 font-semibold">
          Simulated preview
        </span>

        {/* Camera Toggle Button */}
        <button
          onClick={toggleCamera}
          className="flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full bg-white/5 border border-white/10 text-white/80 hover:bg-white/10 transition-colors"
          title={isCameraActive ? 'Turn off camera' : 'Turn on webcam'}
        >
          {isCameraActive ? (
            <>
              <Camera size={13} className="text-[var(--coach-green)]" />
              <span className="flex items-center gap-1">
                <span className="w-1.5 h-1.5 rounded-full bg-[var(--coach-green)] animate-pulse" />
                Live Camera
              </span>
            </>
          ) : (
            <>
              <VideoOff size={13} className="text-[var(--coach-amber)]" />
              <span>Camera Off</span>
            </>
          )}
        </button>
      </div>

      {/* Responsive camera frame */}
      <div className="relative w-full max-w-5xl flex-1 min-h-0 rounded-3xl overflow-hidden bg-black shadow-2xl border border-white/10">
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

        {/* Fallback subject visual if camera is inactive */}
        {!isCameraActive && (
          <div
            className="absolute inset-0 bg-cover bg-center"
            style={{
              backgroundImage:
                'radial-gradient(circle at 50% 40%, rgba(26,30,45,0.92) 0%, rgba(10,12,18,0.98) 75%)',
            }}
          />
        )}

        {/* Top + Bottom gradient overlays for text and control contrast */}
        <div className="absolute inset-0 bg-gradient-to-b from-black/70 via-transparent via-40% to-black/80 pointer-events-none" />

        {/* Scan line effect */}
        <div className="scan absolute left-0 right-0 h-[2px] bg-white pointer-events-none" />

        {/* Top progress bar */}
        <div className="absolute top-0 left-0 right-0 h-[3px] bg-white/15 pointer-events-none">
          <div
            className="h-full transition-[width] duration-500 ease-out"
            style={{ background: 'var(--coach-green)', width: `${progress * 100}%` }}
          />
        </div>

        {/* LIVE badge */}
        <div className="absolute top-6 left-4 flex items-center gap-1.5 rounded-full bg-black/60 border border-white/10 backdrop-blur-md px-3 py-1">
          <span
            className="live-dot w-2 h-2 rounded-full shrink-0"
            style={{ background: isCameraActive ? 'var(--coach-red)' : 'var(--coach-amber)' }}
          />
          <span className="text-[10px] font-bold tracking-widest text-white/80 uppercase">
            {isCameraActive ? 'Live Camera' : 'Simulated'}
          </span>
        </div>

        {/* Set label */}
        <div className="absolute top-14 left-4 text-[11px] font-semibold tracking-wider text-white/60 uppercase">
          Set 1 · Bicep Curl · {currentArm} Arm
        </div>

        {/* Rep counter + form badge */}
        <div className="absolute top-5 right-4 flex flex-col items-end gap-1.5">
          <button
            onClick={handleRepTap}
            className="flex items-end gap-1 leading-none cursor-pointer group"
            title="Click to simulate repetition count"
          >
            <span
              key={repAnimKey}
              className="rep-flash text-6xl font-extrabold text-white tracking-tight tabular-nums group-hover:text-[var(--coach-green)] transition-colors drop-shadow-md"
            >
              {reps}
            </span>
            <div className="flex flex-col items-start mb-2">
              <span className="text-xl font-semibold text-white/60 leading-none">
                /{TOTAL_REPS}
              </span>
              <span className="text-[9px] font-bold tracking-widest text-white/40 uppercase mt-0.5">
                Reps
              </span>
            </div>
          </button>

          {/* Form status badge */}
          <button
            onClick={cycleStatus}
            className={`
              flex items-center gap-1.5 px-3 py-1 rounded-full
              text-[10px] font-bold tracking-wider uppercase
              border backdrop-blur-md transition-all duration-200 cursor-pointer shadow-lg
              ${statusCfg.color} ${statusCfg.bg} ${statusCfg.border}
            `}
            title="Click to toggle form feedback state"
          >
            <span className="text-[8px]">{statusCfg.icon}</span>
            <span>{formStatus}</span>
          </button>
        </div>

        {/* Skeleton AR Overlay */}
        <svg
          className="absolute inset-0 w-full h-full pointer-events-none"
          viewBox="0 0 390 844"
          preserveAspectRatio="xMidYMid meet"
        >
          {/* Bones */}
          {BONES.map(([a, b], i) => (
            <line
              key={i}
              x1={JOINTS[a].x}
              y1={JOINTS[a].y}
              x2={JOINTS[b].x}
              y2={JOINTS[b].y}
              stroke="rgba(255, 255, 255, 0.85)"
              strokeWidth="2.5"
              strokeLinecap="round"
            />
          ))}

          {/* Joints */}
          {(Object.keys(JOINTS) as (keyof typeof JOINTS)[]).map(key => {
            const { x, y } = JOINTS[key]
            return (
              <g key={key}>
                <circle
                  className="joint-ring"
                  cx={x}
                  cy={y}
                  r={12}
                  style={{ fill: 'var(--coach-green)' }}
                />
                <circle
                  className="joint-dot"
                  cx={x}
                  cy={y}
                  r={5}
                  style={{ fill: 'var(--coach-green)' }}
                />
              </g>
            )
          })}

          {/* Tracking bracket around elbow */}
          <g stroke="rgba(0, 230, 118, 0.5)" strokeWidth="1.5" fill="none">
            <path d="M244 402 L244 394 L252 394" strokeLinecap="round" />
            <path d="M304 402 L304 394 L296 394" strokeLinecap="round" />
            <path d="M244 462 L244 470 L252 470" strokeLinecap="round" />
            <path d="M304 462 L304 470 L296 470" strokeLinecap="round" />
          </g>
        </svg>

        {/* Progress label */}
        <div className="absolute bottom-28 left-0 right-0 flex justify-center pointer-events-none">
          <span className="text-xs font-semibold tracking-widest text-white/50 uppercase">
            {Math.round(progress * 100)}% Target Achieved
          </span>
        </div>

        {/* Bottom controls */}
        <div className="absolute bottom-8 left-0 right-0 flex justify-center">
          <div className="flex items-center gap-2 bg-black/70 backdrop-blur-xl border border-white/15 rounded-full px-3 py-2 shadow-2xl">
            {/* Pause / Resume */}
            <button
              onClick={() => setIsPaused(p => !p)}
              className="w-11 h-11 rounded-full flex items-center justify-center transition-colors hover:bg-white/10 active:bg-white/20 cursor-pointer"
              aria-label={isPaused ? 'Resume' : 'Pause'}
              title={isPaused ? 'Resume workout' : 'Pause workout'}
            >
              {isPaused ? <PlayIcon /> : <PauseIcon />}
            </button>

            <div className="w-px h-5 bg-white/20" />

            {/* Switch arm */}
            <button
              onClick={() => setCurrentArm(a => (a === 'Right' ? 'Left' : 'Right'))}
              className="w-11 h-11 rounded-full flex items-center justify-center transition-colors hover:bg-white/10 active:bg-white/20 cursor-pointer"
              aria-label="Switch arm view"
              title="Switch active arm view"
            >
              <SwitchArmIcon />
            </button>

            <div className="w-px h-5 bg-white/20" />

            {/* End set */}
            <button
              onClick={handleStop}
              className="w-11 h-11 rounded-full flex items-center justify-center transition-colors hover:bg-white/10 active:bg-white/20 cursor-pointer"
              aria-label="End set"
              title="End workout session"
            >
              <StopIcon />
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
