import sampleResult from '../mock/result.sample.json'
import failedResult from '../mock/result.failed.sample.json'

export interface RepRow {
  arm: 'left' | 'right'
  rep_number: number
  predicted_class: 'good' | 'elbow' | 'hip_swing' | 'spine_shoulder' | string
  confidence: number
  probabilities: Record<string, number>
  discard_reason: string
  start_time_sec: number | null
  end_time_sec: number | null
}

export interface ResultSummary {
  n_rows: number
  class_counts: Record<string, number>
  class_fractions: Record<string, number>
}

export interface TopDeviation {
  feature: string
  label: string
  set_value: number
  training_good_value: number
  direction: 'higher' | 'lower'
  z_score: number
}

export interface BorderlineRep {
  rep: number
  arm: string
  predicted_class: string
  confidence: number
}

export interface RejectedRep {
  rep: number
  arm: string
  reason: string
}

export interface SetFeedback {
  verdict: string
  top_deviations: TopDeviation[]
  borderline_reps: BorderlineRep[]
  rejected_reps: RejectedRep[]
  session_caveat?: string
  caveat: string
}

export interface AnalysisResult {
  schema_version: number
  status: 'ok' | 'failed' | string
  video_filename: string
  scope_note: string | null
  rows: RepRow[]
  summary: ResultSummary
  warnings: string[]
  feedback?: SetFeedback
  error?: string | null
  isSampleData?: boolean
  run_id?: string
}

export interface RunItem {
  id: string
  source: 'video' | 'csv' | string
  original_filename: string
  timestamp: string
  model_file_name: string
  training_row_count: number
  n_reps: number
  class_counts: Record<string, number>
  rejected_count?: number
}

export type ProcessingStage = 'started' | 'extraction' | 'filtering' | 'predicting' | 'done'

/**
 * Normalizes backend or fixture stage names to the ProcessingStage expected by ProcessingScreen.
 * Maps 'extraction_done' -> 'extraction' and 'filtering_done' -> 'filtering',
 * while preserving 'extraction', 'filtering', 'started', 'predicting', and 'done'.
 */
export function normalizeProcessingStage(stage: string): ProcessingStage {
  switch (stage) {
    case 'extraction':
    case 'extraction_done':
      return 'extraction'
    case 'filtering':
    case 'filtering_done':
      return 'filtering'
    case 'predicting':
      return 'predicting'
    case 'done':
      return 'done'
    case 'started':
    default:
      return 'started'
  }
}

/**
 * Run video analysis.
 * - If ?fixture=failed is passed in URL: returns failed mock fixture.
 * - If ?fixture=sample or ?mock=true is passed: runs 6s mock progression with sample fixture.
 * - Otherwise: uploads to the real FastAPI backend (/api/analyze) and streams real-time stage progress.
 */
export async function analyzeVideo(
  file: File,
  onStageChange?: (stage: ProcessingStage) => void
): Promise<AnalysisResult> {
  const urlParams = new URLSearchParams(window.location.search)
  const isFailedFixture = urlParams.get('fixture') === 'failed'
  const isMockExplicit = urlParams.get('fixture') === 'sample' || urlParams.get('mock') === 'true'

  // Handle explicit mock mode
  if (isFailedFixture || isMockExplicit) {
    const stages: { stage: ProcessingStage; delayMs: number }[] = [
      { stage: 'started', delayMs: 1200 },
      { stage: 'extraction', delayMs: 2000 },
      { stage: 'filtering', delayMs: 1400 },
      { stage: 'predicting', delayMs: 1400 },
    ]

    for (const step of stages) {
      if (onStageChange) onStageChange(normalizeProcessingStage(step.stage))
      await new Promise((resolve) => setTimeout(resolve, step.delayMs))
    }

    if (onStageChange) onStageChange('done')

    if (isFailedFixture) {
      return {
        ...(failedResult as AnalysisResult),
        video_filename: file.name || failedResult.video_filename,
        isSampleData: true,
      }
    }
    return {
      ...(sampleResult as AnalysisResult),
      video_filename: file.name || sampleResult.video_filename,
      isSampleData: true,
    }
  }

  // Real backend inference call with SSE streaming
  const formData = new FormData()
  formData.append('file', file)

  if (onStageChange) {
    onStageChange('started')
  }

  const response = await fetch('/api/analyze', {
    method: 'POST',
    body: formData,
  })

  if (!response.ok) {
    const errorText = await response.text()
    throw new Error(`Server returned ${response.status}: ${errorText || response.statusText}`)
  }

  if (!response.body) {
    throw new Error('No readable response stream received from server.')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let finalResult: AnalysisResult | null = null

  while (true) {
    const { done, value } = await reader.read()
    if (done) break

    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() || '' // Keep trailing incomplete line in buffer

    for (const line of lines) {
      const trimmed = line.trim()
      if (!trimmed.startsWith('data:')) continue

      const jsonStr = trimmed.replace(/^data:\s*/, '')
      if (!jsonStr) continue

      try {
        const payload = JSON.parse(jsonStr)
        if (payload.type === 'progress') {
          if (onStageChange && payload.stage) {
            onStageChange(normalizeProcessingStage(payload.stage))
            // Yield so the browser UI visibly updates each checklist stage
            await new Promise((resolve) => setTimeout(resolve, 1200))
          }
        } else if (payload.type === 'result') {
          finalResult = {
            ...payload.data,
            isSampleData: false,
          }
        } else if (payload.type === 'error') {
          throw new Error(payload.error || 'Server error during video analysis')
        }
      } catch (err) {
        if (err instanceof Error && err.message.includes('Server error')) {
          throw err
        }
        console.warn('Could not parse SSE message:', jsonStr, err)
      }
    }
  }

  if (onStageChange) {
    onStageChange('done')
  }

  if (!finalResult) {
    throw new Error('Analysis completed without returning a result payload.')
  }

  return finalResult
}

export async function analyzeCsv(file: File): Promise<AnalysisResult> {
  const urlParams = new URLSearchParams(window.location.search)
  const isFailedFixture = urlParams.get('fixture') === 'failed'
  const isMockExplicit = urlParams.get('fixture') === 'sample' || urlParams.get('mock') === 'true'

  if (isFailedFixture || isMockExplicit) {
    await new Promise((resolve) => setTimeout(resolve, 300))
    if (isFailedFixture) {
      return {
        ...(failedResult as AnalysisResult),
        video_filename: file.name || failedResult.video_filename,
        isSampleData: true,
      }
    }
    return {
      ...(sampleResult as AnalysisResult),
      video_filename: file.name || sampleResult.video_filename,
      isSampleData: true,
    }
  }

  const formData = new FormData()
  formData.append('file', file)

  const response = await fetch('/api/analyze-csv', {
    method: 'POST',
    body: formData,
  })

  if (!response.ok) {
    let errorDetail = response.statusText
    try {
      const errJson = await response.json()
      errorDetail = errJson.detail || errorDetail
    } catch {
      errorDetail = await response.text()
    }
    throw new Error(errorDetail || `Server returned ${response.status}`)
  }

  const result = await response.json()
  return {
    ...result,
    isSampleData: false,
  }
}

export async function fetchRuns(): Promise<RunItem[]> {
  const urlParams = new URLSearchParams(window.location.search)
  const isMockExplicit = urlParams.get('fixture') === 'sample' || urlParams.get('mock') === 'true'

  if (isMockExplicit) {
    return [
      {
        id: 'mock_run_1',
        source: 'video',
        original_filename: 'without_weights2.mov',
        timestamp: new Date().toISOString(),
        model_file_name: 'curl_form_classifier.joblib',
        training_row_count: 367,
        n_reps: 20,
        class_counts: { good: 20 },
      },
      {
        id: 'mock_run_2',
        source: 'csv',
        original_filename: 'curls_dataset_reps.csv',
        timestamp: new Date(Date.now() - 3600000).toISOString(),
        model_file_name: 'curl_form_classifier.joblib',
        training_row_count: 367,
        n_reps: 20,
        class_counts: { good: 5, hip_swing: 15 },
      },
    ]
  }

  const response = await fetch('/api/runs')
  if (!response.ok) {
    throw new Error(`Failed to fetch runs: ${response.statusText}`)
  }
  return response.json()
}

export async function fetchRun(runId: string): Promise<AnalysisResult> {
  const urlParams = new URLSearchParams(window.location.search)
  const isMockExplicit = urlParams.get('fixture') === 'sample' || urlParams.get('mock') === 'true'

  if (isMockExplicit) {
    return {
      ...(sampleResult as AnalysisResult),
      video_filename: 'mock_run_' + runId,
      isSampleData: true,
    }
  }

  const response = await fetch(`/api/runs/${runId}`)
  if (!response.ok) {
    throw new Error(`Failed to fetch run ${runId}: ${response.statusText}`)
  }
  return response.json()
}

export async function repredictRun(runId: string): Promise<AnalysisResult> {
  const response = await fetch(`/api/runs/${runId}/repredict`, { method: 'POST' })
  if (!response.ok) {
    let errorDetail = response.statusText
    try {
      const errJson = await response.json()
      errorDetail = errJson.detail || errorDetail
    } catch {
      errorDetail = await response.text()
    }
    throw new Error(errorDetail || `Failed to re-run model: ${response.statusText}`)
  }
  return response.json()
}
