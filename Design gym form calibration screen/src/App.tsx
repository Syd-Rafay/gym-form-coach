import { ThemeProvider } from '@figma/astraui'
import CalibrationScreen from './components/CalibrationScreen'

export default function App() {
  return (
    <ThemeProvider>
      <CalibrationScreen />
    </ThemeProvider>
  )
}
