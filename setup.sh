#!/usr/bin/env bash
# NutriGuard Global - One-click setup script
# Usage: bash setup.sh

set -e  # Exit on any error

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No color

log()    { echo -e "${BLUE}[setup]${NC} $*"; }
ok()     { echo -e "${GREEN}[  ok ]${NC} $*"; }
warn()   { echo -e "${YELLOW}[ warn]${NC} $*"; }
error()  { echo -e "${RED}[error]${NC} $*"; exit 1; }

echo ""
echo "🌍 NutriGuard Global - Setup"
echo "=============================="
echo ""

# ── 1. Python venv ─────────────────────────────────────────────────────────

log "Setting up Python virtual environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    ok "Created .venv"
else
    ok ".venv already exists"
fi

source .venv/bin/activate
log "Activated .venv"

# ── 2. Dependencies ────────────────────────────────────────────────────────

log "Installing Python dependencies (this may take 2-3 minutes)..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
ok "Dependencies installed"

# ── 3. Env file ────────────────────────────────────────────────────────────

if [ ! -f ".env" ]; then
    cp .env.example .env
    warn ".env created from template. Fill in TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN before running!"
else
    ok ".env already exists"
fi

# ── 4. Ollama models ────────────────────────────────────────────────────────

log "Checking Ollama installation..."
if ! command -v ollama &>/dev/null; then
    warn "Ollama not found. Install from https://ollama.ai then run:"
    warn "  ollama pull qwen3-vl:2b"
    warn "  ollama pull phi3.5-mini-instruct-q4_0"
else
    ok "Ollama found: $(ollama --version)"

    log "Pulling vision model (qwen3-vl:2b) ~1.8GB..."
    ollama pull qwen3-vl:2b || warn "Vision model pull failed. Try manually: ollama pull qwen3-vl:2b"

    log "Pulling text model (phi3.5-mini-instruct-q4_0) ~2.2GB..."
    ollama pull phi3.5-mini-instruct-q4_0 || warn "Text model pull failed. Try manually: ollama pull phi3.5-mini-instruct-q4_0"

    ok "Models ready"
fi

# ── 5. Redis ───────────────────────────────────────────────────────────────

log "Checking Redis..."
if command -v docker &>/dev/null; then
    if docker ps --filter "name=redis-nutriguard" --format "{{.Names}}" | grep -q "redis-nutriguard"; then
        ok "Redis container already running"
    else
        log "Starting Redis container..."
        docker run -d -p 6379:6379 --name redis-nutriguard redis:alpine
        ok "Redis started on port 6379"
    fi
elif command -v redis-server &>/dev/null; then
    if redis-cli ping 2>/dev/null | grep -q PONG; then
        ok "Redis already running"
    else
        redis-server --daemonize yes --port 6379
        ok "Redis started (native)"
    fi
else
    warn "Neither Docker nor redis-server found."
    warn "Install with: brew install redis && brew services start redis"
    warn "   OR: docker run -d -p 6379:6379 redis:alpine"
fi

# ── 6. ngrok hint ─────────────────────────────────────────────────────────

echo ""
echo "────────────────────────────────────────────"
echo "  Setup complete! Next steps:"
echo "────────────────────────────────────────────"
echo ""
echo "  1. Edit .env and fill in Twilio credentials"
echo ""
echo "  2. Start the server:"
echo "     source .venv/bin/activate"
echo "     python main.py"
echo ""
echo "  3. Expose publicly (in another terminal):"
echo "     ngrok http 8000"
echo ""
echo "  4. Set Twilio WhatsApp Sandbox webhook:"
echo "     https://<your-ngrok>.ngrok-free.app/whatsapp"
echo ""
echo "  5. Test health: http://localhost:8000/health"
echo "  6. View API docs: http://localhost:8000/docs"
echo ""
echo "  Demo flow:"
echo "    WhatsApp → 'Hi' → '1' → 'Nshima na Fanta' → send a food photo"
echo ""
