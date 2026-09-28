import { useState, useCallback } from 'react';

const TOTAL_REPS = 10;
const INITIAL_REPS = 4;

type FormStatus = 'GOOD FORM' | 'TOO FAST' | 'ELBOW FLARE';

const STATUS_CONFIG: Record<FormStatus, { color: string; bg: string; border: string; icon: string }> = {
  'GOOD FORM':   { color: 'text-[var(--coach-green)]', bg: 'bg-[var(--coach-green)]/12', border: 'border-[var(--coach-green)]/35', icon: '●' },
  'TOO FAST':    { color: 'text-[var(--coach-amber)]', bg: 'bg-[var(--coach-amber)]/12', border: 'border-[var(--coach-amber)]/35', icon: '▲' },
  'ELBOW FLARE': { color: 'text-[var(--coach-amber)]', bg: 'bg-[var(--coach-amber)]/12', border: 'border-[var(--coach-amber)]/35', icon: '▲' },
};

// Skeleton joints in SVG viewBox coordinates (390 × 844)
// Positioned to overlay a right-arm bicep curl, mid-rep
const JOINTS = {
  shoulder: { x: 248, y: 282 },
  elbow:    { x: 274, y: 432 },
  wrist:    { x: 224, y: 360 },
};

const BONES: [keyof typeof JOINTS, keyof typeof JOINTS][] = [
  ['shoulder', 'elbow'],
  ['elbow', 'wrist'],
];

function PauseIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
      <rect x="4" y="3" width="3.5" height="12" rx="1" fill="white" />
      <rect x="10.5" y="3" width="3.5" height="12" rx="1" fill="white" />
    </svg>
  );
}

function PlayIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
      <polygon points="5,2.5 15.5,9 5,15.5" fill="white" />
    </svg>
  );
}

function SwitchArmIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
      <path d="M3 6.5H17M17 6.5L13.5 3M17 6.5L13.5 10" stroke="white" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M17 13.5H3M3 13.5L6.5 10M3 13.5L6.5 17" stroke="white" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function StopIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
      <rect x="3.5" y="3.5" width="11" height="11" rx="2" fill="#FF453A" />
    </svg>
  );
}

export default function App() {
  const [reps, setReps] = useState(INITIAL_REPS);
  const [formStatus, setFormStatus] = useState<FormStatus>('GOOD FORM');
  const [isPaused, setIsPaused] = useState(false);
  const [repAnimKey, setRepAnimKey] = useState(0);

  const progress = reps / TOTAL_REPS;
  const statusCfg = STATUS_CONFIG[formStatus];

  const handleRepTap = useCallback(() => {
    if (reps < TOTAL_REPS) {
      setReps(r => r + 1);
      setRepAnimKey(k => k + 1);
    }
  }, [reps]);

  const cycleStatus = useCallback(() => {
    setFormStatus(s =>
      s === 'GOOD FORM' ? 'TOO FAST' :
      s === 'TOO FAST'  ? 'ELBOW FLARE' : 'GOOD FORM'
    );
  }, []);

  return (
    <div className="flex items-center justify-center min-h-screen" style={{ background: 'var(--coach-bg)' }}>
      {/* Mobile frame */}
      <div className="relative w-[390px] h-[844px] overflow-hidden bg-black select-none">

        {/* ── Camera feed ── */}
        <img
          src="https://images.unsplash.com/photo-1674834727149-00812f907676?w=390&h=844&fit=crop&auto=format"
          alt="Live camera: person performing bicep curl"
          className="absolute inset-0 w-full h-full object-cover"
          draggable={false}
        />

        {/* Slight desaturate + darken to feel like a camera feed */}
        <div className="absolute inset-0 bg-black/20 mix-blend-multiply" />

        {/* Gradient vignette: top + bottom */}
        <div className="absolute inset-0 bg-gradient-to-b from-black/65 via-transparent via-45% to-black/72 pointer-events-none" />

        {/* Subtle scan line */}
        <div className="scan absolute left-0 right-0 h-[2px] bg-white pointer-events-none" />

        {/* ── Top progress bar ── */}
        <div className="absolute top-0 left-0 right-0 h-[3px] bg-white/8 pointer-events-none">
          <div
            className="h-full transition-[width] duration-700 ease-out"
            style={{ background: 'var(--coach-green)', width: `${progress * 100}%` }}
          />
        </div>

        {/* ── LIVE badge · top-left ── */}
        <div className="absolute top-[46px] left-4 flex items-center gap-1.5 rounded-full bg-black/40 border border-white/10 backdrop-blur-sm px-3 py-[6px]">
          <span className="live-dot w-[7px] h-[7px] rounded-full shrink-0" style={{ background: 'var(--coach-red)' }} />
          <span className="font-body text-[10px] font-semibold tracking-[0.18em] text-white/75 uppercase">Live</span>
        </div>

        {/* Set label */}
        <div className="absolute top-[78px] left-4 font-display text-[11px] font-semibold tracking-[0.16em] text-white/38 uppercase">
          Set 2 · Bicep Curl · Right
        </div>

        {/* ── Rep counter + form badge · top-right ── */}
        <div className="absolute top-[38px] right-4 flex flex-col items-end gap-[6px]">

          {/* Counter — tap to increment (demo) */}
          <button
            onClick={handleRepTap}
            className="flex items-end gap-[3px] leading-none"
            aria-label="Tap to add rep"
          >
            <span
              key={repAnimKey}
              className="rep-flash font-display text-[68px] font-extrabold leading-none text-white tracking-tight tabular-nums"
            >
              {reps}
            </span>
            <div className="flex flex-col items-start mb-[10px]">
              <span className="font-display text-[26px] font-semibold text-white/45 leading-none">
                /{TOTAL_REPS}
              </span>
              <span className="font-display text-[10px] font-semibold tracking-[0.22em] text-white/38 uppercase mt-[2px]">
                REPS
              </span>
            </div>
          </button>

          {/* Form status badge — tap to cycle (demo) */}
          <button
            onClick={cycleStatus}
            className={`
              flex items-center gap-[5px] px-[10px] py-[5px] rounded-full
              text-[10px] font-body font-semibold tracking-[0.1em] uppercase
              border backdrop-blur-sm transition-all duration-300
              ${statusCfg.color} ${statusCfg.bg} ${statusCfg.border}
            `}
          >
            <span className="text-[8px]">{statusCfg.icon}</span>
            {formStatus}
          </button>
        </div>

        {/* ── Skeleton overlay ── */}
        <svg
          className="absolute inset-0 w-full h-full pointer-events-none"
          viewBox="0 0 390 844"
          preserveAspectRatio="xMidYMid slice"
        >
          <defs>
            <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
              <feGaussianBlur stdDeviation="2.5" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Bone lines */}
          {BONES.map(([a, b], i) => (
            <line
              key={i}
              x1={JOINTS[a].x} y1={JOINTS[a].y}
              x2={JOINTS[b].x} y2={JOINTS[b].y}
              stroke="rgba(255,255,255,0.55)"
              strokeWidth="1.8"
              strokeLinecap="round"
              filter="url(#glow)"
            />
          ))}

          {/* Joints */}
          {(Object.keys(JOINTS) as (keyof typeof JOINTS)[]).map((key) => {
            const { x, y } = JOINTS[key];
            return (
              <g key={key}>
                {/* Outer pulse ring */}
                <circle className="joint-ring" cx={x} cy={y} r={11} style={{ fill: 'var(--coach-green)' }} />
                {/* Inner dot */}
                <circle className="joint-dot" cx={x} cy={y} r={5} style={{ fill: 'var(--coach-green)' }} filter="url(#glow)" />
              </g>
            );
          })}

          {/* Corner AR-tracking brackets */}
          {[
            { x: 160, y: 220, rx: 1, ry: 1 },
          ].map((_, i) => null)}

          {/* Tracking bracket top-left of arm area */}
          <g stroke="rgba(255,255,255,0.25)" strokeWidth="1.5" fill="none">
            <path d="M168 224 L168 214 L178 214" strokeLinecap="round" />
            <path d="M310 224 L310 214 L300 214" strokeLinecap="round" />
            <path d="M168 468 L168 478 L178 478" strokeLinecap="round" />
            <path d="M310 468 L310 478 L300 478" strokeLinecap="round" />
          </g>
        </svg>

        {/* ── Bottom control row ── */}
        <div className="absolute bottom-10 left-0 right-0 flex justify-center pointer-events-none">
          <div className="pointer-events-auto flex items-center gap-[2px] bg-black/52 backdrop-blur-xl border border-white/10 rounded-full px-2 py-2 shadow-[0_4px_32px_rgba(0,0,0,0.5)]">

            {/* Pause / Resume */}
            <button
              onClick={() => setIsPaused(p => !p)}
              className="w-12 h-12 rounded-full flex items-center justify-center transition-colors hover:bg-white/10 active:bg-white/15"
              aria-label={isPaused ? 'Resume' : 'Pause'}
            >
              {isPaused ? <PlayIcon /> : <PauseIcon />}
            </button>

            <div className="w-px h-5 bg-white/15 mx-1" />

            {/* Switch arm */}
            <button
              className="w-12 h-12 rounded-full flex items-center justify-center transition-colors hover:bg-white/10 active:bg-white/15"
              aria-label="Switch arm view"
            >
              <SwitchArmIcon />
            </button>

            <div className="w-px h-5 bg-white/15 mx-1" />

            {/* End set */}
            <button
              className="w-12 h-12 rounded-full flex items-center justify-center transition-colors hover:bg-white/10 active:bg-white/15"
              aria-label="End set"
            >
              <StopIcon />
            </button>
          </div>
        </div>

        {/* Set progress label, bottom-left */}
        <div className="absolute bottom-[154px] left-0 right-0 flex justify-center pointer-events-none">
          <div className="font-display text-[11px] font-semibold tracking-[0.14em] text-white/30 uppercase">
            {Math.round(progress * 100)}% complete
          </div>
        </div>

      </div>
    </div>
  );
}
