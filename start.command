#!/bin/zsh
# Double-click this file in Finder to start the Gym Form Coach app.
# It opens two Terminal tabs: one for the FastAPI backend, one for Vite.

REPO="$( cd "$( dirname "$0" )" && pwd )"

# Open a new Terminal tab for the backend
osascript <<EOF
tell application "Terminal"
    activate
    -- Backend tab
    do script "cd '$REPO' && echo '=== Backend (FastAPI) ===' && .venv/bin/uvicorn src.api.server:app --port 8000"
    -- Frontend tab
    tell application "System Events" to keystroke "t" using command down
    delay 0.5
    do script "cd '$REPO' && echo '=== Frontend (Vite) ===' && pnpm --prefix frontend dev" in front window
end tell
EOF

# Wait a moment then open the browser
sleep 4
open http://localhost:8443
