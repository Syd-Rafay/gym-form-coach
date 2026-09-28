interface BodyOutlineOverlayProps {
  aligned: boolean
}

export default function BodyOutlineOverlay({ aligned }: BodyOutlineOverlayProps) {
  const strokeColor = aligned
    ? 'var(--coach-silhouette-aligned)'
    : 'var(--coach-silhouette)'

  return (
    <div className="absolute inset-0 z-10 flex items-center justify-center pointer-events-none">
      <svg
        viewBox="0 0 220 520"
        width="220"
        height="520"
        fill="none"
        aria-hidden="true"
        style={{ transition: 'all 0.6s ease' }}
      >
        {/* Head */}
        <ellipse
          cx="110"
          cy="46"
          rx="32"
          ry="38"
          stroke={strokeColor}
          strokeWidth="1.5"
          style={{ transition: 'stroke 0.6s ease' }}
        />

        {/* Neck */}
        <path
          d="M96 82 L96 104 Q110 112 124 104 L124 82"
          stroke={strokeColor}
          strokeWidth="1.5"
          strokeLinecap="round"
          style={{ transition: 'stroke 0.6s ease' }}
        />

        {/* Shoulders and torso */}
        <path
          d="M96 104 Q60 108 44 128 L36 200 Q36 208 44 210 L64 214 L64 310 Q64 322 72 326 L148 326 Q156 322 156 310 L156 214 L176 210 Q184 208 184 200 L176 128 Q160 108 124 104"
          stroke={strokeColor}
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          style={{ transition: 'stroke 0.6s ease' }}
        />

        {/* Left arm */}
        <path
          d="M44 128 L24 210 Q22 220 28 226 L38 270 Q40 278 46 278 L52 278 Q58 278 60 270 L64 214"
          stroke={strokeColor}
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          style={{ transition: 'stroke 0.6s ease' }}
        />

        {/* Right arm */}
        <path
          d="M176 128 L196 210 Q198 220 192 226 L182 270 Q180 278 174 278 L168 278 Q162 278 160 270 L156 214"
          stroke={strokeColor}
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          style={{ transition: 'stroke 0.6s ease' }}
        />

        {/* Hips and legs split */}
        <path
          d="M64 310 Q64 332 72 342 L88 342 Q100 342 104 332 L110 326 L116 332 Q120 342 132 342 L148 342 Q156 332 156 310"
          stroke={strokeColor}
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          style={{ transition: 'stroke 0.6s ease' }}
        />

        {/* Left leg */}
        <path
          d="M88 342 L82 440 Q80 450 78 460 Q76 472 84 476 L96 476 Q104 474 104 464 L104 332"
          stroke={strokeColor}
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          style={{ transition: 'stroke 0.6s ease' }}
        />

        {/* Right leg */}
        <path
          d="M132 342 L138 440 Q140 450 142 460 Q144 472 136 476 L124 476 Q116 474 116 464 L116 332"
          stroke={strokeColor}
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          style={{ transition: 'stroke 0.6s ease' }}
        />

        {/* Left foot */}
        <path
          d="M78 460 Q70 472 68 480 Q66 488 76 490 L96 490 Q104 488 104 480"
          stroke={strokeColor}
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          style={{ transition: 'stroke 0.6s ease' }}
        />

        {/* Right foot */}
        <path
          d="M142 460 Q150 472 152 480 Q154 488 144 490 L124 490 Q116 488 116 480"
          stroke={strokeColor}
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          style={{ transition: 'stroke 0.6s ease' }}
        />

        {/* Corner alignment marks — thin L-brackets at the four body extremes */}
        {/* Top-left of head area */}
        <path d="M70 4 L58 4 L58 16" stroke={strokeColor} strokeWidth="1" strokeLinecap="round" opacity="0.5" style={{ transition: 'stroke 0.6s ease' }} />
        {/* Top-right of head area */}
        <path d="M150 4 L162 4 L162 16" stroke={strokeColor} strokeWidth="1" strokeLinecap="round" opacity="0.5" style={{ transition: 'stroke 0.6s ease' }} />
        {/* Bottom-left of feet */}
        <path d="M58 504 L58 516 L70 516" stroke={strokeColor} strokeWidth="1" strokeLinecap="round" opacity="0.5" style={{ transition: 'stroke 0.6s ease' }} />
        {/* Bottom-right of feet */}
        <path d="M162 504 L162 516 L150 516" stroke={strokeColor} strokeWidth="1" strokeLinecap="round" opacity="0.5" style={{ transition: 'stroke 0.6s ease' }} />

        {/* Center vertical guide line — very subtle */}
        <line
          x1="110" y1="0" x2="110" y2="520"
          stroke={strokeColor}
          strokeWidth="0.5"
          strokeDasharray="4 8"
          opacity="0.25"
          style={{ transition: 'stroke 0.6s ease' }}
        />
      </svg>
    </div>
  )
}
