import { useEffect, useRef, useState, useCallback } from 'react'

export interface UseWebcamResult {
  videoRef: React.RefObject<HTMLVideoElement | null>
  isActive: boolean
  error: string | null
  start: () => Promise<void>
  stop: () => void
  toggle: () => void
}

export function useWebcam(autoStart = true): UseWebcamResult {
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const [isActive, setIsActive] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const stop = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => {
        try {
          track.stop()
        } catch (_) {}
      })
      streamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    setIsActive(false)
  }, [])

  const start = useCallback(async () => {
    stop()
    setError(null)

    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      setError('Media devices API not supported in this browser.')
      setIsActive(false)
      return
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      })

      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        try {
          await videoRef.current.play()
        } catch (_) {}
      }
      setIsActive(true)
    } catch (err: any) {
      console.warn('Webcam access was not granted or failed:', err)
      setError(err?.name === 'NotAllowedError' ? 'Camera permission was denied.' : 'Camera not found or unavailable.')
      setIsActive(false)
    }
  }, [stop])

  const toggle = useCallback(() => {
    if (isActive) {
      stop()
    } else {
      start()
    }
  }, [isActive, start, stop])

  useEffect(() => {
    if (autoStart) {
      start()
    }
    return () => {
      stop()
    }
  }, [autoStart, start, stop])

  return {
    videoRef,
    isActive,
    error,
    start,
    stop,
    toggle,
  }
}
