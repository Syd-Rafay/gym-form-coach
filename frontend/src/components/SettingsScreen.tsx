import React, { useState } from 'react'
import { Badge, SwitchField, Avatar } from '@figma/astraui'
import {
  AlertCircle,
  CheckCircle2,
  ChevronRight,
  Camera,
  Sliders,
  User,
  Volume2,
} from 'lucide-react'
import AppSidebar, { NavSection } from './AppSidebar'

interface SettingsRowProps {
  label: string
  sublabel?: string
  leadingSlot?: React.ReactNode
  trailingSlot?: React.ReactNode
  onClick?: () => void
  danger?: boolean
}

function SettingsRow({
  label,
  sublabel,
  leadingSlot,
  trailingSlot,
  onClick,
  danger,
}: SettingsRowProps) {
  const isClickable = Boolean(onClick)

  return (
    <div
      onClick={onClick}
      className={`flex items-center justify-between py-md border-b border-border-secondary last:border-0 ${
        isClickable ? 'cursor-pointer hover:bg-white/5 px-2 -mx-2 rounded-lg transition-colors' : ''
      }`}
    >
      <div className="flex items-center gap-md">
        {leadingSlot && <span className="shrink-0">{leadingSlot}</span>}
        <div>
          <p className={`text-label-sm font-medium ${danger ? 'text-[var(--coach-red)]' : 'text-text-primary'}`}>
            {label}
          </p>
          {sublabel && <p className="text-xs text-text-secondary mt-0.5">{sublabel}</p>}
        </div>
      </div>
      {trailingSlot && <span className="shrink-0 flex items-center gap-sm">{trailingSlot}</span>}
    </div>
  )
}

function SettingsSection({
  title,
  icon,
  children,
}: {
  title: string
  icon?: React.ReactNode
  children: React.ReactNode
}) {
  return (
    <div className="rounded-corner-lg border border-white/8 bg-surface-bg px-xl pt-lg pb-md">
      <div className="flex items-center gap-2 mb-md">
        {icon}
        <h2 className="text-label text-text-primary font-semibold">{title}</h2>
      </div>
      {children}
    </div>
  )
}

interface SettingsScreenProps {
  onNavigate: (section: NavSection) => void
  onOpenCalibration: () => void
}

export default function SettingsScreen({ onNavigate, onOpenCalibration }: SettingsScreenProps) {
  const [metricUnits, setMetricUnits] = useState(false)
  const [showCounter, setShowCounter] = useState(true)
  const [audioFeedback, setAudioFeedback] = useState(true)

  return (
    <div
      className="flex h-screen w-screen overflow-hidden"
      style={{ backgroundColor: 'var(--coach-bg)', fontFamily: 'var(--coach-font)' }}
    >
      <AppSidebar activeSection="settings" onNavigate={onNavigate} />

      <main className="flex flex-1 flex-col overflow-y-auto p-2xl">
        <div className="w-full max-w-3xl mx-auto flex flex-col gap-xl">
        <div className="flex flex-col gap-xs mb-md">
          <div className="flex items-center gap-3">
            <h1 className="text-title text-text-primary">Settings & Preferences</h1>
            <span className="rounded-full bg-amber-500/10 border border-amber-500/30 px-2.5 py-0.5 text-xs text-amber-400 font-semibold">
              Simulated preview
            </span>
          </div>
          <p className="text-label-sm text-text-secondary">
            Configure camera setup, biomechanical feedback sensitivity, and unit display.
          </p>
        </div>

        {/* Camera & Calibration */}
        <SettingsSection
          title="Camera & Pose Calibration"
          icon={<Camera size={18} className="text-[var(--coach-green)]" />}
        >
          <SettingsRow
            label="Re-run Monocular Setup"
            sublabel="Guide camera framing, distance, and bilateral posture"
            onClick={onOpenCalibration}
            trailingSlot={
              <div className="flex items-center gap-1.5 text-xs text-[var(--coach-green)] font-medium">
                <span>Start</span>
                <ChevronRight size={16} />
              </div>
            }
          />
          <SettingsRow
            label="Bicep Curl Posture Baseline"
            sublabel="Multi-signal movement gate & shoulder tilt tolerance: 25.0°"
            leadingSlot={<CheckCircle2 size={16} className="text-[var(--coach-green)]" />}
            trailingSlot={
              <span style={{ '--success': 'var(--coach-green)' } as React.CSSProperties}>
                <Badge label="CALIBRATED" variant="success" />
              </span>
            }
          />
          <SettingsRow
            label="Squat Posture Baseline"
            sublabel="Depth and hip-crease angle tracking"
            leadingSlot={<AlertCircle size={16} className="text-[var(--coach-amber)]" />}
            trailingSlot={
              <span style={{ '--warning': 'var(--coach-amber)' } as React.CSSProperties}>
                <Badge label="STANDBY" variant="warning" />
              </span>
            }
          />
        </SettingsSection>

        {/* Workout HUD Preferences */}
        <SettingsSection
          title="Workout Display & Feedback"
          icon={<Sliders size={18} className="text-text-secondary" />}
        >
          <SettingsRow
            label="Metric Units"
            sublabel="Display kilograms (kg) and centimeters (cm)"
            trailingSlot={
              <SwitchField
                label="Metric Units"
                showLabel={false}
                hasDescription={false}
                isSelected={metricUnits}
                onChange={setMetricUnits}
              />
            }
          />
          <SettingsRow
            label="Live Repetition Counter"
            sublabel="Render bold HUD count during active sets"
            trailingSlot={
              <SwitchField
                label="Show Rep Counter"
                showLabel={false}
                hasDescription={false}
                isSelected={showCounter}
                onChange={setShowCounter}
              />
            }
          />
          <SettingsRow
            label="Audio Cues"
            sublabel="Play chime upon successful rep completion"
            trailingSlot={
              <SwitchField
                label="Audio Cues"
                showLabel={false}
                hasDescription={false}
                isSelected={audioFeedback}
                onChange={setAudioFeedback}
              />
            }
          />
        </SettingsSection>

        {/* Account & Profile */}
        <SettingsSection
          title="Account & System Info"
          icon={<User size={18} className="text-text-secondary" />}
        >
          <SettingsRow
            label="Student Lifter"
            sublabel="EE FYP Evaluation Mode · Local System"
            leadingSlot={<Avatar type="initial" initials="U" size="small" shape="circle" />}
            trailingSlot={<ChevronRight size={16} className="text-text-secondary" />}
          />
          <SettingsRow
            label="Model Version"
            sublabel="Multinomial Logistic Regression v1 (22 kinematic features)"
            trailingSlot={<span className="text-xs text-white/50 font-mono">v1.0.0</span>}
          />
          <SettingsRow
            label="FastAPI Backend Endpoint"
            sublabel="Streaming inference active on http://127.0.0.1:8000"
            trailingSlot={<span className="text-xs text-[var(--coach-green)]">Connected</span>}
          />
        </SettingsSection>
        </div>
      </main>
    </div>
  )
}
