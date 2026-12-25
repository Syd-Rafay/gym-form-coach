import React, { useEffect, useState } from 'react'
import { ThemeProvider, useTheme, Button } from '@figma/astraui'
import {
  Zap,
  ArrowDownToLine,
  Plus,
  Play,
  UploadCloud,
  Camera,
} from 'lucide-react'

import AppSidebar, { NavSection } from './components/AppSidebar'
import UploadScreen from './components/UploadScreen'
import ProcessingScreen from './components/ProcessingScreen'
import SetSummaryScreen from './components/SetSummaryScreen'
import HistoryScreen from './components/HistoryScreen'
import SettingsScreen from './components/SettingsScreen'
import CalibrationScreen from './components/CalibrationScreen'
import LiveCoachingScreen from './components/LiveCoachingScreen'
import { analyzeVideo, analyzeCsv, fetchRun, AnalysisResult, ProcessingStage } from './api/client'
import sampleResult from './mock/result.sample.json'
import test4Result from './mock/result.test4.json'
import test8Result from './mock/result.test8.json'

/* ─── Exercise data ──────────────────────────────────────────────────────── */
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
    descriptor: 'Upper body · Unilateral · 4-Class ML Model',
    available: true,
  },
  {
    id: 'squat',
    name: 'Squat',
    Icon: ArrowDownToLine,
    descriptor: 'Lower body · Bilateral · Heuristic Gate',
    available: false,
  },
]

type ExerciseStep = 'select' | 'upload' | 'processing' | 'result'
type ActiveView = 'exercises' | 'history' | 'settings' | 'calibration' | 'live'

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
      {!available && (
        <span className="absolute top-4 right-4 rounded-full border border-white/10 bg-white/5 px-2.5 py-0.5 text-[10px] uppercase tracking-wider text-white/50">
          Coming soon
        </span>
      )}

      {/* Icon */}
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

      <span className="text-label font-medium" style={{ color: 'var(--coach-text-primary)' }}>
        {name}
      </span>

      <span className="text-label-sm" style={{ color: 'var(--coach-text-secondary)' }}>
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
      <span className="text-label font-medium" style={{ color: 'var(--coach-text-primary)' }}>
        More exercises
      </span>
      <span className="text-label-sm" style={{ color: 'var(--coach-text-secondary)' }}>
        Bench press & lateral raises
      </span>
    </div>
  )
}

/* ─── Exercise Selection View ────────────────────────────────────────────── */
function ExerciseSelectionScreen({
  onProceedUpload,
  onStartLive,
  onOpenCalibration,
  onNavigate,
}: {
  onProceedUpload: () => void
  onStartLive: () => void
  onOpenCalibration: () => void
  onNavigate: (section: NavSection) => void
}) {
  const [selectedId, setSelectedId] = useState<string | null>('bicep-curl')

  return (
    <div
      className="flex h-screen w-screen overflow-hidden"
      style={{ background: 'var(--coach-bg)', fontFamily: 'var(--coach-font)' }}
    >
      <AppSidebar activeSection="exercises" onNavigate={onNavigate} />

      <main className="flex flex-1 flex-col p-2xl overflow-y-auto">
        <div className="w-full max-w-4xl mx-auto flex flex-col gap-2xl">
        {/* Header */}
        <div className="flex flex-col gap-xs">
          <h1 className="text-title" style={{ color: 'var(--coach-text-primary)' }}>
            Exercise Selection
          </h1>
          <p className="text-label-sm" style={{ color: 'var(--coach-text-secondary)' }}>
            Choose an exercise and select between offline video evaluation or live AI camera coaching.
          </p>
        </div>

        {/* Exercise grid */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-xl">
          {EXERCISES.map(ex => (
            <ExerciseCard
              key={ex.id}
              exercise={ex}
              selected={selectedId === ex.id}
              onSelect={() => setSelectedId(ex.id)}
            />
          ))}
          <PlaceholderCard />
        </div>

        {/* Workout Mode Action Cards */}
        <div className="flex flex-col gap-md">
          <span className="text-xs font-semibold tracking-wider uppercase text-white/40">
            Select Coaching Mode
          </span>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-lg">
            {/* Mode 1: Offline Video Review */}
            <div
              className="flex flex-col justify-between p-xl rounded-corner-lg border border-white/8 bg-surface-bg gap-lg transition-colors hover:border-[var(--coach-green)]/40"
            >
              <div className="flex flex-col gap-2">
                <div className="flex items-center gap-2 text-[var(--coach-green)]">
                  <UploadCloud size={20} />
                  <span className="text-sm font-semibold">Video Review Mode</span>
                </div>
                <p className="text-xs text-text-secondary leading-relaxed">
                  Upload phone recordings (.mp4/.mov). Runs full 5-stage kinematic filtering & 4-class classifier.
                </p>
              </div>

              <div style={{ '--brand-primary': 'var(--coach-green)' } as React.CSSProperties}>
                <Button
                  variant="primary"
                  disabled={!selectedId}
                  onClick={onProceedUpload}
                >
                  Continue to Upload
                </Button>
              </div>
            </div>

            {/* Mode 2: Interactive Live Coach */}
            <div
              className="flex flex-col justify-between p-xl rounded-corner-lg border border-white/8 bg-surface-bg gap-lg transition-colors hover:border-[var(--coach-green)]/40"
            >
              <div className="flex flex-col gap-2">
                <div className="flex items-center gap-2 text-white">
                  <Play size={20} className="text-[var(--coach-green)]" />
                  <span className="text-sm font-semibold">Live AI Camera HUD</span>
                  <span className="rounded-full bg-amber-500/10 border border-amber-500/30 px-2 py-0.5 text-[10px] uppercase tracking-wider text-amber-400 font-semibold">
                    Simulated preview
                  </span>
                </div>
                <p className="text-xs text-text-secondary leading-relaxed">
                  Interactive real-time workout tracking with joint skeleton overlays, live rep counting, and form cues.
                </p>
              </div>

              <button
                onClick={onStartLive}
                disabled={!selectedId}
                className="w-full flex items-center justify-center gap-2 rounded-full border border-white/15 bg-white/5 py-2.5 px-4 text-xs font-semibold text-white transition-all hover:bg-white/10 active:scale-98"
              >
                <Play size={14} />
                <span>Launch Live Session</span>
              </button>
            </div>
          </div>
        </div>

        {/* Camera Setup shortcut */}
        <div className="flex items-center justify-between p-lg rounded-xl border border-white/6 bg-white/[0.02]">
          <div className="flex items-center gap-3">
            <Camera size={18} className="text-white/50" />
            <span className="text-xs text-text-secondary">
              First time in this workout space? Verify your camera framing.
            </span>
          </div>

          <button
            onClick={onOpenCalibration}
            className="text-xs font-semibold text-[var(--coach-green)] hover:underline"
          >
            Run Calibration Guide →
          </button>
        </div>
        </div>
      </main>
    </div>
  )
}

/* ─── Main App Coordinator ───────────────────────────────────────────────── */
export default function App() {
  const [activeView, setActiveView] = useState<ActiveView>(() => {
    const params = new URLSearchParams(window.location.search)
    const v = params.get('view')
    if (v === 'history' || v === 'settings' || v === 'calibration' || v === 'live') {
      return v as ActiveView
    }
    return 'exercises'
  })
  const [exerciseStep, setExerciseStep] = useState<ExerciseStep>(() => {
    const params = new URLSearchParams(window.location.search)
    const fix = params.get('fixture')
    if (fix === 'test4' || fix === 'test8' || fix === 'sample') {
      return 'result'
    }
    const s = params.get('step')
    if (s === 'upload' || s === 'select' || s === 'processing' || s === 'result') {
      return s as ExerciseStep
    }
    return 'select'
  })
  const [previousView, setPreviousView] = useState<ActiveView>('exercises')

  const [videoFile, setVideoFile] = useState<File | null>(null)
  const [processingStage, setProcessingStage] = useState<ProcessingStage>('started')
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(() => {
    const params = new URLSearchParams(window.location.search)
    const fix = params.get('fixture')
    if (fix === 'test4') return test4Result as AnalysisResult
    if (fix === 'test8') return test8Result as AnalysisResult
    if (fix === 'sample') return sampleResult as AnalysisResult
    if (params.get('step') === 'result') return sampleResult as AnalysisResult
    return null
  })

  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    const runId = params.get('run_id')
    if (runId) {
      fetchRun(runId)
        .then((res) => {
          setAnalysisResult(res)
          setActiveView('exercises')
          setExerciseStep('result')
        })
        .catch((e) => console.error('Failed to load run from URL:', e))
    }
  }, [])

  function navigateTo(section: NavSection) {
    setActiveView(section)
    if (section === 'exercises') {
      setExerciseStep('select')
    }
  }

  function handleOpenCalibration() {
    setPreviousView(activeView)
    setActiveView('calibration')
  }

  function handleExitCalibration() {
    setActiveView(previousView || 'exercises')
  }

  async function handleStartAnalysis(file: File, isCsv: boolean = false) {
    setVideoFile(file)
    setExerciseStep('processing')
    setProcessingStage('started')

    try {
      let result: AnalysisResult
      if (isCsv) {
        setProcessingStage('predicting')
        result = await analyzeCsv(file)
        setProcessingStage('done')
      } else {
        result = await analyzeVideo(file, stage => {
          setProcessingStage(stage)
        })
      }
      setAnalysisResult(result)
      setExerciseStep('result')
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
      setExerciseStep('result')
    }
  }

  function handleOpenRunResult(result: AnalysisResult) {
    setAnalysisResult(result)
    setActiveView('exercises')
    setExerciseStep('result')
  }

  function handleResetReview() {
    setVideoFile(null)
    setAnalysisResult(null)
    setExerciseStep('upload')
  }

  return (
    <ThemeProvider>
      <DarkModeSetter />

      {/* ── View: History & Progress ── */}
      {activeView === 'history' && (
        <HistoryScreen
          onNavigate={navigateTo}
          onStartNewWorkout={() => {
            setActiveView('exercises')
            setExerciseStep('select')
          }}
          onOpenRun={handleOpenRunResult}
        />
      )}

      {/* ── View: Settings & Profile ── */}
      {activeView === 'settings' && (
        <SettingsScreen
          onNavigate={navigateTo}
          onOpenCalibration={handleOpenCalibration}
        />
      )}

      {/* ── View: Camera Calibration ── */}
      {activeView === 'calibration' && (
        <CalibrationScreen onBack={handleExitCalibration} />
      )}

      {/* ── View: Live AI Coaching HUD ── */}
      {activeView === 'live' && (
        <LiveCoachingScreen
          onBack={() => setActiveView('exercises')}
          onFinish={() => {
            setActiveView('exercises')
            setExerciseStep('select')
          }}
        />
      )}

      {/* ── View: Exercises & Video Review Flow ── */}
      {activeView === 'exercises' && (
        <>
          {exerciseStep === 'select' && (
            <ExerciseSelectionScreen
              onProceedUpload={() => setExerciseStep('upload')}
              onStartLive={() => setActiveView('live')}
              onOpenCalibration={handleOpenCalibration}
              onNavigate={navigateTo}
            />
          )}

          {exerciseStep === 'upload' && (
            <UploadScreen
              onAnalyze={handleStartAnalysis}
              onBack={() => setExerciseStep('select')}
            />
          )}

          {exerciseStep === 'processing' && (
            <ProcessingScreen
              stage={processingStage}
              fileName={videoFile?.name || 'video_recording.mov'}
            />
          )}

          {exerciseStep === 'result' && analysisResult && (
            <SetSummaryScreen
              result={analysisResult}
              onTryAgain={handleResetReview}
            />
          )}
        </>
      )}
    </ThemeProvider>
  )
}
