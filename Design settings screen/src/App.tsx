import {
  Avatar,
  Badge,
  SidebarButton,
  SidebarNavigation,
  SwitchField,
  ThemeProvider,
} from '@figma/astraui'
import {
  AlertCircle,
  BarChart2,
  CheckCircle2,
  ChevronRight,
  Dumbbell,
  Settings,
  User,
} from 'lucide-react'

interface SettingsRowProps {
  label: string
  sublabel?: string
  leadingSlot?: React.ReactNode
  trailingSlot?: React.ReactNode
  danger?: boolean
}

function SettingsRow({ label, sublabel, leadingSlot, trailingSlot, danger }: SettingsRowProps) {
  return (
    <div className="flex items-center justify-between py-sm border-b border-border-primary last:border-0">
      <div className="flex items-center gap-md">
        {leadingSlot && <span className="shrink-0">{leadingSlot}</span>}
        <div>
          <p className={`text-label-sm ${danger ? 'text-danger' : 'text-text-primary'}`}>
            {label}
          </p>
          {sublabel && <p className="text-video-title text-text-secondary">{sublabel}</p>}
        </div>
      </div>
      {trailingSlot && <span className="shrink-0 flex items-center gap-sm">{trailingSlot}</span>}
    </div>
  )
}

function SettingsSection({
  title,
  children,
  className = '',
}: {
  title: string
  children: React.ReactNode
  className?: string
}) {
  return (
    <div className={`bg-surface-bg rounded-corner-lg px-xl pt-lg pb-sm mb-xl ${className}`}>
      <p className="text-label text-text-primary mb-md">{title}</p>
      {children}
    </div>
  )
}

export default function App() {
  return (
    <ThemeProvider>
      <div className="flex h-screen" style={{ background: 'var(--coach-bg)' }}>
        <SidebarNavigation
          footer={
            <>
              {/* Settings icon in footer is always static — never receives active per app convention */}
              <SidebarButton icon={<Settings className="size-full" strokeWidth={1.5} />} />
              <Avatar type="initial" initials="U" size="medium" shape="circle" />
            </>
          }
        >
          <SidebarButton icon={<Dumbbell className="size-full" strokeWidth={1.5} />} />
          <SidebarButton icon={<BarChart2 className="size-full" strokeWidth={1.5} />} />
          {/* User is active: Settings maps to the User (profile/account) top-nav anchor */}
          <SidebarButton icon={<User className="size-full" strokeWidth={1.5} />} active />
        </SidebarNavigation>

        <main
          className="flex-1 overflow-y-auto p-2xl"
          style={{ background: 'var(--coach-bg)' }}
        >
          <p className="text-title text-text-primary mb-2xl">Settings</p>

          {/* Camera & Calibration */}
          <SettingsSection title="Camera & Calibration">
            <SettingsRow
              label="Re-run Camera Setup"
              sublabel="Recalibrate your camera position"
              trailingSlot={<ChevronRight size={16} className="text-text-secondary" />}
            />
            <SettingsRow
              label="Bicep Curl"
              sublabel="Range of motion calibrated"
              leadingSlot={<CheckCircle2 size={16} color="var(--coach-green)" />}
              trailingSlot={
                <div className="coach-status-badge">
                  <Badge label="CALIBRATED" variant="success" />
                </div>
              }
            />
            <SettingsRow
              label="Squat"
              sublabel="Not yet calibrated"
              leadingSlot={<AlertCircle size={16} color="var(--coach-amber)" />}
              trailingSlot={
                <div className="coach-status-badge">
                  <Badge label="UNCALIBRATED" variant="warning" />
                </div>
              }
            />
          </SettingsSection>

          {/* Units & Display */}
          <SettingsSection title="Units & Display">
            <SettingsRow
              label="Metric Units"
              sublabel="Use kg and cm"
              trailingSlot={
                <SwitchField
                  label="Metric Units"
                  showLabel={false}
                  hasDescription={false}
                  defaultSelected={false}
                />
              }
            />
            <SettingsRow
              label="Show Rep Counter"
              sublabel="Display live rep count during sets"
              trailingSlot={
                <SwitchField
                  label="Show Rep Counter"
                  showLabel={false}
                  hasDescription={false}
                  defaultSelected={true}
                />
              }
            />
          </SettingsSection>

          {/* Account & Profile */}
          <SettingsSection title="Account & Profile">
            <SettingsRow
              label="User"
              sublabel="user@example.com"
              leadingSlot={<Avatar type="initial" initials="U" size="small" shape="circle" />}
              trailingSlot={<ChevronRight size={16} className="text-text-secondary" />}
            />
            <SettingsRow label="Sign Out" danger />
          </SettingsSection>
        </main>
      </div>
    </ThemeProvider>
  )
}
