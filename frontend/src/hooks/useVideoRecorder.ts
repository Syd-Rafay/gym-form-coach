import { useCallback, useEffect, useRef, useState } from "react"

interface RecordingFormat {
  mimeType: "video/mp4" | "video/quicktime"
  extension: "mp4" | "mov"
}

const RECORDING_FORMATS: RecordingFormat[] = [
  { mimeType: "video/mp4", extension: "mp4" },
  { mimeType: "video/quicktime", extension: "mov" },
]

export interface UseVideoRecorderResult {
  videoRef: React.RefObject<HTMLVideoElement | null>
  previewCanvasRef: React.RefObject<HTMLCanvasElement | null>
  isRecording: boolean
  isStarting: boolean
  isCancelling: boolean
  error: string | null
  cameraSettings: string | null
  start: () => Promise<void>
  stop: () => void
  cancel: () => void
}

interface UseVideoRecorderOptions {
  onRecordingReady: (file: File) => void
}

export function useVideoRecorder({
  onRecordingReady,
}: UseVideoRecorderOptions): UseVideoRecorderResult {
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const canvasStreamRef = useRef<MediaStream | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const animationFrameRef = useRef<number | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const discardRecordingRef = useRef(false)
  const onRecordingReadyRef = useRef(onRecordingReady)
  const mountedRef = useRef(false)
  const [isRecording, setIsRecording] = useState(false)
  const [isStarting, setIsStarting] = useState(false)
  const [isCancelling, setIsCancelling] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [cameraSettings, setCameraSettings] = useState<string | null>(null)

  onRecordingReadyRef.current = onRecordingReady

  const releaseStream = useCallback(() => {
    if (animationFrameRef.current !== null) {
      cancelAnimationFrame(animationFrameRef.current)
      animationFrameRef.current = null
    }
    canvasStreamRef.current?.getTracks().forEach((track) => track.stop())
    canvasStreamRef.current = null
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
  }, [])

  const start = useCallback(async () => {
    setError(null)
    setIsCancelling(false)
    setCameraSettings(null)

    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices?.getUserMedia
    ) {
      setError("Camera access is not available in this browser.")
      return
    }
    if (typeof MediaRecorder === "undefined") {
      setError("Video recording is not supported in this browser.")
      return
    }

    const supportedFormats = RECORDING_FORMATS.filter((format) =>
      MediaRecorder.isTypeSupported(format.mimeType),
    )
    if (supportedFormats.length === 0) {
      setError(
        "This browser cannot record an MP4 or MOV format accepted by the analyzer. WebM recording is not enabled.",
      )
      return
    }

    setIsStarting(true)
    let stream: MediaStream | null = null

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 1920 },
          height: { ideal: 1080 },
          frameRate: { ideal: 60 },
        },
        audio: false,
      })

      if (!mountedRef.current) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }

      streamRef.current = stream
      const track = stream.getVideoTracks()[0]
      if (!track) {
        throw new Error("No video track was provided by the selected camera.")
      }

      const settings = track.getSettings()
      const width = settings.width || videoRef.current?.videoWidth || 0
      const height = settings.height || videoRef.current?.videoHeight || 0
      const resolution =
        width && height ? `${width} × ${height}` : "Unknown resolution"
      const frameRate =
        typeof settings.frameRate === "number"
          ? `${settings.frameRate.toFixed(1)} fps`
          : "Unknown frame rate"
      setCameraSettings(`${resolution} at ${frameRate}`)

      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }

      const canvas = previewCanvasRef.current
      const context = canvas?.getContext("2d")
      if (!canvas || !context || !width || !height || !canvas.captureStream) {
        throw new Error(
          "This browser cannot create a corrected camera recording. Please use a browser with canvas recording support.",
        )
      }

      canvas.width = width
      canvas.height = height
      const drawCorrectedFrame = () => {
        if (!videoRef.current || !canvas || !context) return
        context.save()
        context.translate(canvas.width, 0)
        context.scale(-1, 1)
        context.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height)
        context.restore()
        animationFrameRef.current = requestAnimationFrame(drawCorrectedFrame)
      }
      drawCorrectedFrame()

      const correctedStream = canvas.captureStream(
        settings.frameRate && settings.frameRate > 0 ? settings.frameRate : 60,
      )
      canvasStreamRef.current = correctedStream

      let recorder: MediaRecorder | null = null
      let selectedFormat: RecordingFormat | null = null
      let recorderError: unknown = null
      for (const format of supportedFormats) {
        try {
          recorder = new MediaRecorder(correctedStream, {
            mimeType: format.mimeType,
          })
          selectedFormat = format
          break
        } catch (err) {
          recorderError = err
        }
      }

      if (!recorder || !selectedFormat) {
        throw new Error(
          recorderError instanceof Error
            ? `The browser could not start an accepted MP4/MOV recorder: ${recorderError.message}`
            : "The browser could not start an accepted MP4/MOV recorder.",
        )
      }

      chunksRef.current = []
      discardRecordingRef.current = false
      let recordingFailed = false
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0 && !discardRecordingRef.current) {
          chunksRef.current.push(event.data)
        }
      }
      recorder.onerror = () => {
        recordingFailed = true
        chunksRef.current = []
        setError(
          "The browser reported an error while recording. Please try again.",
        )
        setIsCancelling(false)
        releaseStream()
        recorderRef.current = null
        setIsRecording(false)
      }
      recorder.onstop = () => {
        recorderRef.current = null
        setIsRecording(false)
        releaseStream()

        if (discardRecordingRef.current) {
          chunksRef.current = []
          discardRecordingRef.current = false
          setIsCancelling(false)
          return
        }

        if (recordingFailed) return

        const actualMimeType = recorder.mimeType.split(";", 1)[0].toLowerCase()
        if (actualMimeType !== selectedFormat?.mimeType) {
          setError(
            `The browser produced an unexpected recording format (${actualMimeType || "unknown"}). Only MP4 or MOV is accepted.`,
          )
          return
        }

        const blob = new Blob(chunksRef.current, { type: recorder.mimeType })
        chunksRef.current = []
        if (blob.size === 0) {
          setError("The recording was empty. Please record again.")
          return
        }

        const file = new File(
          [blob],
          `workout-recording-${Date.now()}.${selectedFormat.extension}`,
          { type: recorder.mimeType },
        )
        onRecordingReadyRef.current(file)
      }

      recorderRef.current = recorder
      recorder.start(1000)
      setIsRecording(true)
    } catch (err) {
      releaseStream()
      if (mountedRef.current) {
        const message =
          err instanceof Error
            ? err.message
            : "Could not start the camera recording."
        setError(message)
      }
    } finally {
      if (mountedRef.current) {
        setIsStarting(false)
      }
      if (stream && streamRef.current !== stream) {
        stream.getTracks().forEach((track) => track.stop())
      }
    }
  }, [releaseStream])

  const stop = useCallback(() => {
    const recorder = recorderRef.current
    if (recorder && recorder.state !== "inactive") {
      recorder.stop()
    }
  }, [])

  const cancel = useCallback(() => {
    const recorder = recorderRef.current
    if (!recorder || recorder.state === "inactive") return

    discardRecordingRef.current = true
    chunksRef.current = []
    setError(null)
    setIsCancelling(true)
    setIsRecording(false)
    recorder.stop()
    releaseStream()
  }, [releaseStream])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      const recorder = recorderRef.current
      if (recorder) {
        discardRecordingRef.current = true
        chunksRef.current = []
        recorder.ondataavailable = null
        recorder.onerror = null
        recorder.onstop = null
        if (recorder.state !== "inactive") {
          recorder.stop()
        }
      }
      recorderRef.current = null
      releaseStream()
    }
  }, [releaseStream])

  return {
    videoRef,
    previewCanvasRef,
    isRecording,
    isStarting,
    isCancelling,
    error,
    cameraSettings,
    start,
    stop,
    cancel,
  }
}
