import { ThemeProvider } from '@figma/astraui'
import SetSummaryScreen from './components/SetSummaryScreen'

export default function App() {
  return (
    <ThemeProvider>
      <SetSummaryScreen
        repsDone={10}
        repsTarget={10}
        goodReps={8}
        flawedReps={2}
        durationSeconds={59.7}
        onContinue={() => {}}
        onEndSession={() => {}}
      />
    </ThemeProvider>
  )
}
