import React, { useEffect, useState } from 'react'
import {
  ThemeProvider,
  useTheme,
  SidebarNavigation,
  SidebarButton,
  Button,
  Avatar,
} from '@figma/astraui'
import {
  Dumbbell,
  BarChart2,
  User,
  Settings,
  Zap,
  ArrowDownToLine,
  Plus,
} from 'lucide-react'

import UploadScreen from './components/UploadScreen'
import ProcessingScreen from './components/ProcessingScreen'
import SetSummaryScreen from './components/SetSummaryScreen'
import { analyzeVideo, AnalysisResult, ProcessingStage } from './api/client'

/* ─── Exercise data — only Bicep Curl is selectable in Review Mode ───────── */
interface ExerciseItem {
  id: string
  name: string
  Icon: React.ElementType
  descriptor: string
  available: boolean
}

const EXERCISES: ExerciseItem[] = [
  {
    id: 'bicep-curl',
    name: 'Bicep Curl',
    Icon: Zap,
    descriptor: 'Upper body · Unilateral',
    available: true,
  },
  {
    id: 'squat',
    name: 'Squat',
    Icon: ArrowDownToLine,
    descriptor: 'Lower body · Bilateral',
    available: false,
  },
]

type AppStep = 'exercise_select' | 'upload' | 'processing' | 'result'

/* ─── Dark-mode forcer ───────────────────────────────────────────────────── */
function DarkModeSetter() {
  const { setTheme } = useTheme()
  useEffect(() => {
    setTheme('dark')
  }, [setTheme])
  return null
}

/* ─── Exercise card ─────────────────────────────────────────────────────── */
function ExerciseCard({
  exercise,
  selected,
  onSelect,
}: {
  exercise: ExerciseItem
  selected: boolean
  onSelect: () => void
}) {
  const { name, Icon, descriptor, available } = exercise

  return (
    <div
      onClick={available ? onSelect : undefined}
      className={`flex flex-col gap-md rounded-corner-lg p-2xl transition-all duration-150 relative ${
        available ? 'cursor-pointer' : 'cursor-not-allowed opacity-50'
      }`}
      style={{
        background: 'var(--coach-surface)',
        border: `var(--coach-border-width-selected) solid ${
          selected ? 'var(--coach-border-selected)' : 'var(--coach-border)'
        }`,
        fontFamily: 'var(--coach-font)',
      }}
    >
      {/* Coming soon badge for disabled exercises */}
      {!available && (
        <span className="absolute top-4 right-4 rounded-full border border-white/10 bg-white/5 px-2.5 py-0.5 text-[10px] uppercase tracking-wider text-white/50">
          Coming soon
        </span>
      )}

      {/* Icon area */}
      <div
        className="flex items-center justify-center rounded-corner-md"
        style={{
          width: 48,
          height: 48,
          background: selected
            ? 'rgba(0, 230, 118, 0.10)'
            : 'rgba(255, 255, 255, 0.05)',
          color: selected ? 'var(--coach-green)' : 'var(--coach-text-secondary)',
          transition: 'background 150ms, color 150ms',
        }}
      >
        <Icon size={24} strokeWidth={1.5} />
      </div>

      {/* Name */}
      <span
        className="text-label"
        style={{ color: 'var(--coach-text-primary)' }}
      >
        {name}
      </span>

      {/* Descriptor */}
      <span
        className="text-label-sm"
        style={{ color: 'var(--coach-text-secondary)' }}
      >
        {descriptor}
      </span>
    </div>
  )
}

/* ─── Placeholder card ───────────────────────────────────────────────────── */
function PlaceholderCard() {
  return (
    <div
      className="flex flex-col gap-md rounded-corner-lg p-2xl pointer-events-none select-none"
      style={{
        background: 'var(--coach-surface)',
        border: 'var(--coach-border-width) solid var(--coach-border)',
        opacity: 0.3,
        fontFamily: 'var(--coach-font)',
      }}
    >
      <div
        className="flex items-center justify-center rounded-corner-md"
        style={{
          width: 48,
          height: 48,
          background: 'rgba(255, 255, 255, 0.05)',
          color: 'var(--coach-text-muted)',
        }}
      >
        <Plus size={24} strokeWidth={1.5} />
      </div>
      <span className="text-label" style={{ color: 'var(--coach-text-primary)' }}>
        More coming soon
      </span>
      <span className="text-label-sm" style={{ color: 'var(--coach-text-secondary)' }}>
        Exercises are being added
      </span>
    </div>
  )
}

/* ─── Exercise Selection View ────────────────────────────────────────────── */
function ExerciseSelectionScreen({ onProceed }: { onProceed: () => void }) {
  const [selectedId, setSelectedId] = useState<string | null>('bicep-curl')

  return (
    <div
      className="flex h-screen"
      style={{ background: 'var(--coach-bg)', fontFamily: 'var(--coach-font)' }}
    >
      {/* ── Sidebar ── */}
      <SidebarNavigation
        footer={
          <>
            <SidebarButton
              icon={<Settings className="size-full" strokeWidth={1.5} />}
            />
            <Avatar type="placeholder" size="medium" shape="circle" />
          </>
        }
      >
        <SidebarButton
          active
          icon={<Dumbbell className="size-full" strokeWidth={1.5} />}
        />
        <SidebarButton
          icon={<BarChart2 className="size-full" strokeWidth={1.5} />}
        />
        <SidebarButton
          icon={<User className="size-full" strokeWidth={1.5} />}
        />
      </SidebarNavigation>

      {/* ── Main content ── */}
      <main className="flex flex-1 flex-col p-2xl gap-2xl overflow-y-auto">
        {/* Header */}
        <div className="flex flex-col gap-xs">
          <h1
            className="text-title"
            style={{ color: 'var(--coach-text-primary)' }}
          >
            Select Exercise
          </h1>
          <p
            className="text-label-sm"
            style={{ color: 'var(--coach-text-secondary)' }}
          >
            Choose an exercise to begin offline video review analysis.
          </p>
        </div>

        {/* Exercise grid */}
        <div className="grid grid-cols-2 gap-xl max-w-2xl">
          {EXERCISES.map((ex) => (
            <ExerciseCard
              key={ex.id}
              exercise={ex}
              selected={selectedId === ex.id}
              onSelect={() => setSelectedId(ex.id)}
            />
          ))}
          <PlaceholderCard />
        </div>

        {/* Spacer */}
        <div className="flex-1" />

        {/* Proceed button */}
        <div
          style={
            selectedId
              ? ({ '--brand-primary': 'var(--coach-green)' } as React.CSSProperties)
              : undefined
          }
        >
          <Button
            variant="primary"
            disabled={!selectedId}
            onClick={onProceed}
          >
            Continue to Upload
          </Button>
        </div>
      </main>
    </div>
  )
}

/* ─── Main App Coordinator ───────────────────────────────────────────────── */
export default function App() {
  const [step, setStep] = useState<AppStep>('exercise_select')
  const [videoFile, setVideoFile] = useState<File | null>(null)
  const [processingStage, setProcessingStage] = useState<ProcessingStage>('started')
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null)

  async function handleStartAnalysis(file: File) {
    setVideoFile(file)
    setStep('processing')
    setProcessingStage('started')

    try {
      const result = await analyzeVideo(file, (stage) => {
        setProcessingStage(stage)
      })
      setAnalysisResult(result)
      setStep('result')
    } catch (err) {
      console.error('Analysis error:', err)
      setAnalysisResult({
        schema_version: 1,
        status: 'failed',
        video_filename: file.name,
        scope_note: null,
        rows: [],
        summary: { n_rows: 0, class_counts: {}, class_fractions: {} },
        warnings: [],
        error: String(err),
        isSampleData: true,
      })
      setStep('result')
    }
  }

  function handleReset() {
    setVideoFile(null)
    setAnalysisResult(null)
    setStep('upload')
  }

  return (
    <ThemeProvider>
      <DarkModeSetter />

      {step === 'exercise_select' && (
        <ExerciseSelectionScreen onProceed={() => setStep('upload')} />
      )}

      {step === 'upload' && (
        <UploadScreen
          onAnalyze={handleStartAnalysis}
          onBack={() => setStep('exercise_select')}
        />
      )}

      {step === 'processing' && (
        <ProcessingScreen
          stage={processingStage}
          fileName={videoFile?.name || 'video_recording.mov'}
        />
      )}

      {step === 'result' && analysisResult && (
        <SetSummaryScreen
          result={analysisResult}
          onTryAgain={handleReset}
        />
      )}
    </ThemeProvider>
  )
}
