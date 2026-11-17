import React from 'react'
import { SidebarNavigation, SidebarButton, Avatar } from '@figma/astraui'
import { Dumbbell, BarChart2, User, Settings } from 'lucide-react'

export type NavSection = 'exercises' | 'history' | 'settings'

interface AppSidebarProps {
  activeSection: NavSection
  onNavigate: (section: NavSection) => void
}

export default function AppSidebar({ activeSection, onNavigate }: AppSidebarProps) {
  return (
    <SidebarNavigation
      footer={
        <>
          <SidebarButton
            icon={<Settings className="size-full" strokeWidth={1.5} />}
            onClick={() => onNavigate('settings')}
            title="Settings"
          />
          <div
            onClick={() => onNavigate('settings')}
            className="cursor-pointer transition-opacity hover:opacity-80"
            title="User Profile"
          >
            <Avatar type="initial" initials="U" size="medium" shape="circle" />
          </div>
        </>
      }
    >
      <SidebarButton
        active={activeSection === 'exercises'}
        icon={<Dumbbell className="size-full" strokeWidth={1.5} />}
        onClick={() => onNavigate('exercises')}
        title="Exercises"
      />
      <SidebarButton
        active={activeSection === 'history'}
        icon={<BarChart2 className="size-full" strokeWidth={1.5} />}
        onClick={() => onNavigate('history')}
        title="History & Progress"
      />
      <SidebarButton
        active={activeSection === 'settings'}
        icon={<User className="size-full" strokeWidth={1.5} />}
        onClick={() => onNavigate('settings')}
        title="Profile & Settings"
      />
    </SidebarNavigation>
  )
}
