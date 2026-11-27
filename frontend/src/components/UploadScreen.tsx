import React, { useState, useRef } from "react"
import { Button, ButtonGroup } from "@figma/astraui"
import {
  UploadCloud,
  FileVideo,
  FileSpreadsheet,
  AlertCircle,
  ArrowLeft,
  Camera,
} from "lucide-react"
import { useVideoRecorder } from "../hooks/useVideoRecorder"

type UploadMode = "video" | "csv" | "record"

interface UploadScreenProps {
  onAnalyze: (file: File, isCsv: boolean) => void
  onBack: () => void
}

export default function UploadScreen({ onAnalyze, onBack }: UploadScreenProps) {
  const [uploadMode, setUploadMode] = useState<UploadMode>("video")
  const [file, setFile] = useState<File | null>(null)
  const [isDragging, setIsDragging] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const recorder = useVideoRecorder({
    onRecordingReady: (recordedFile) => onAnalyze(recordedFile, false),
  })

  function handleFiles(files: FileList | null) {
    if (!files || files.length === 0) return
    const selected = files[0]
    const ext = selected.name.toLowerCase()

    if (uploadMode === "video") {
      if (ext.endsWith(".mp4") || ext.endsWith(".mov")) {
        setFile(selected)
      } else {
        alert("Please upload a .mp4 or .mov video file.")
      }
    } else {
      if (ext.endsWith(".csv")) {
        setFile(selected)
      } else {
        alert("Please upload a .csv repetitions dataset.")
      }
    }
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault()
    setIsDragging(false)
    handleFiles(e.dataTransfer.files)
  }

  function handleDragOver(e: React.DragEvent) {
    e.preventDefault()
    setIsDragging(true)
  }

  function handleDragLeave(e: React.DragEvent) {
    e.preventDefault()
    setIsDragging(false)
  }

  function switchMode(mode: UploadMode) {
    if (recorder.isStarting || recorder.isRecording) return
    setUploadMode(mode)
    setFile(null)
    if (fileInputRef.current) {
      fileInputRef.current.value = ""
    }
  }

  return (
    <div
      className="flex min-h-screen flex-col items-center justify-center p-6"
      style={{
        background: "var(--coach-bg)",
        fontFamily: "var(--coach-font)",
      }}
    >
      <div
        className="relative z-10 w-full max-w-lg rounded-2xl p-6 sm:p-8 flex flex-col gap-6"
        style={{
          background: "var(--coach-surface-elevated)",
          border: "1px solid var(--coach-border)",
          boxShadow:
            "0 32px 80px rgba(0,0,0,0.72), 0 0 0 1px rgba(255,255,255,0.04)",
        }}
      >
        {/* Navigation / Header */}
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onBack}
            className="flex size-8 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-white/70 hover:bg-white/10 hover:text-white transition-colors"
            title="Back to exercise selection"
          >
            <ArrowLeft size={16} />
          </button>
          <div className="flex flex-col">
            <h1 className="text-xl font-bold text-white">
              Choose Exercise Input
            </h1>
            <p className="text-xs text-white/50">
              Exercise: Bicep Curl (Standard / Supinated)
            </p>
          </div>
        </div>

        {/* Mode Selector Tabs */}
        <div className="grid grid-cols-3 p-1 rounded-xl bg-white/5 border border-white/10">
          <button
            type="button"
            onClick={() => switchMode("video")}
            disabled={recorder.isStarting || recorder.isRecording}
            className={`flex items-center justify-center gap-2 py-2 px-3 rounded-lg text-xs font-semibold transition-all ${
              uploadMode === "video"
                ? "bg-[var(--coach-green)] text-black shadow-sm"
                : "text-white/60 hover:text-white"
            }`}
          >
            <FileVideo size={14} />
            <span>Video</span>
          </button>

          <button
            type="button"
            onClick={() => switchMode("csv")}
            disabled={recorder.isStarting || recorder.isRecording}
            className={`flex items-center justify-center gap-2 py-2 px-3 rounded-lg text-xs font-semibold transition-all ${
              uploadMode === "csv"
                ? "bg-[var(--coach-green)] text-black shadow-sm"
                : "text-white/60 hover:text-white"
            }`}
          >
            <FileSpreadsheet size={14} />
            <span>CSV</span>
          </button>

          <button
            type="button"
            onClick={() => switchMode("record")}
            disabled={recorder.isStarting || recorder.isRecording}
            className={`flex items-center justify-center gap-2 py-2 px-3 rounded-lg text-xs font-semibold transition-all ${
              uploadMode === "record"
                ? "bg-[var(--coach-green)] text-black shadow-sm"
                : "text-white/60 hover:text-white"
            }`}
          >
            <Camera size={14} />
            <span>Record</span>
          </button>
        </div>

        {/* Short Hint */}
        {uploadMode === "csv" ? (
          <div className="flex items-start gap-2.5 rounded-xl border border-sky-500/20 bg-sky-500/5 p-3 text-xs text-sky-200">
            <FileSpreadsheet
              size={16}
              className="text-sky-400 shrink-0 mt-0.5"
            />
            <div>
              <span className="font-semibold text-sky-400">
                Instant Evaluation:{" "}
              </span>
              <span>Per-rep CSV from a previous run. No video needed.</span>
            </div>
          </div>
        ) : null}
        {uploadMode === "record" ? (
          <div className="flex items-start gap-2.5 rounded-xl border border-sky-500/20 bg-sky-500/5 p-3 text-xs text-sky-200">
            <Camera size={16} className="text-sky-400 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold text-sky-400">
                Record and analyze:{" "}
              </span>
              <span>
                Stop recording to automatically run the offline form analysis.
                No live coaching.
              </span>
            </div>
          </div>
        ) : null}

        {/* Scope Note Box */}
        <div className="flex items-start gap-3 rounded-xl border border-emerald-500/20 bg-emerald-500/5 p-3.5 text-xs text-white/80">
          <AlertCircle size={16} className="text-emerald-400 shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold text-emerald-400">
              Review Mode Scope:{" "}
            </span>
            <span>
              Unweighted bicep curls, palms up, camera facing you, review mode
            </span>
          </div>
        </div>

        {uploadMode === "record" ? (
          <div className="flex flex-col gap-4">
            <div className="relative">
              <video
                ref={recorder.videoRef}
                autoPlay
                muted
                playsInline
                aria-hidden="true"
                tabIndex={-1}
                className="pointer-events-none absolute size-px opacity-0"
              />
              <canvas
                ref={recorder.previewCanvasRef}
                aria-label="Horizontally corrected camera preview and recording"
                className="aspect-video w-full rounded-xl border border-white/10 bg-black object-contain"
              />
              <p className="text-center text-[10px] text-white/50">
                Corrected orientation is used for preview and analysis.
              </p>
            </div>
            <p className="text-center text-xs text-white/60" aria-live="polite">
              {recorder.cameraSettings
                ? `Actual camera: ${recorder.cameraSettings} (requested 1920 × 1080 at 60 fps)`
                : "Camera will request 1920 × 1080 at 60 fps; available settings may differ."}
            </p>
            {recorder.error ? (
              <p
                role="alert"
                className="rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-200"
              >
                {recorder.error}
              </p>
            ) : null}
            <div className="flex justify-center gap-3">
              {recorder.isRecording ? (
                <>
                  <Button variant="primary" onClick={recorder.stop}>
                    Stop and Analyze
                  </Button>
                  <button
                    type="button"
                    onClick={recorder.cancel}
                    className="rounded-lg border border-red-400/40 bg-red-500/10 px-4 py-2 text-sm font-semibold text-red-200 transition-colors hover:bg-red-500/20"
                  >
                    Cancel and Discard
                  </button>
                </>
              ) : (
                <Button
                  variant="primary"
                  disabled={recorder.isStarting || recorder.isCancelling}
                  onClick={() => void recorder.start()}
                >
                  {recorder.isStarting
                    ? "Starting Camera…"
                    : recorder.isCancelling
                      ? "Discarding Recording…"
                      : "Start Recording"}
                </Button>
              )}
            </div>
            {recorder.isCancelling ? (
              <p role="status" className="text-center text-xs text-white/60">
                Recording discarded. No analysis was run.
              </p>
            ) : null}
          </div>
        ) : (
          <>
            <div
              onDrop={handleDrop}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onClick={() => fileInputRef.current?.click()}
              className="relative flex flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed p-8 text-center cursor-pointer transition-all duration-150"
              style={{
                borderColor: isDragging
                  ? "var(--coach-green)"
                  : file
                    ? "rgba(0, 230, 118, 0.4)"
                    : "rgba(255, 255, 255, 0.15)",
                background: isDragging
                  ? "rgba(0, 230, 118, 0.05)"
                  : file
                    ? "rgba(0, 230, 118, 0.02)"
                    : "rgba(255, 255, 255, 0.02)",
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept={
                  uploadMode === "video"
                    ? ".mp4,.mov,video/mp4,video/quicktime"
                    : ".csv,text/csv"
                }
                className="hidden"
                onChange={(e) => handleFiles(e.target.files)}
              />

              {file ? (
                <div className="flex flex-col items-center gap-2">
                  <div className="flex size-12 items-center justify-center rounded-full bg-emerald-500/10 text-emerald-400">
                    {uploadMode === "video" ? (
                      <FileVideo size={24} />
                    ) : (
                      <FileSpreadsheet size={24} />
                    )}
                  </div>
                  <p className="font-semibold text-sm text-white">
                    {file.name}
                  </p>
                  <p className="text-xs text-white/40">
                    {(file.size / 1024).toFixed(1)} KB • Click or drop to
                    replace
                  </p>
                </div>
              ) : (
                <div className="flex flex-col items-center gap-2">
                  <div className="flex size-12 items-center justify-center rounded-full bg-white/5 text-white/60">
                    <UploadCloud size={24} />
                  </div>
                  <div>
                    <p className="text-sm font-medium text-white">
                      {uploadMode === "video"
                        ? "Drag and drop your workout video here"
                        : "Drag and drop curls_dataset_reps.csv here"}
                    </p>
                    <p className="text-xs text-white/40 mt-1">
                      {uploadMode === "video"
                        ? "Supports .mp4 or .mov files"
                        : "Requires per-rep feature extraction CSV"}
                    </p>
                  </div>
                  <span className="mt-2 rounded-md border border-white/10 bg-white/5 px-3 py-1 text-xs text-white/70">
                    Browse file
                  </span>
                </div>
              )}
            </div>

            <div
              style={
                file
                  ? {
                      "--brand-primary": "var(--coach-green)",
                    } as React.CSSProperties
                  : undefined
              }
            >
              <ButtonGroup align="justify">
                <Button
                  variant="primary"
                  disabled={!file}
                  onClick={() => file && onAnalyze(file, uploadMode === "csv")}
                >
                  {uploadMode === "video" ? "Analyze Video" : "Analyze CSV"}
                </Button>
              </ButtonGroup>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
