#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# stop.sh — หยุดระบบ ThaiSook RAG API + ngrok tunnel
# ─────────────────────────────────────────────────────────────

PID_DIR="/tmp/thaisook"
RAG_PID="$PID_DIR/rag.pid"
NGROK_PID="$PID_DIR/ngrok.pid"

# ── สี ───────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${GREEN}[✔]${NC} $*"; }
warn()  { echo -e "${YELLOW}[!]${NC} $*"; }

# ── หยุด process จาก PID file ────────────────────────────────
stop_pid() {
    local name="$1"
    local pidfile="$2"

    if [[ -f "$pidfile" ]]; then
        local pid
        pid=$(cat "$pidfile")
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid"
            # รอให้ process หยุดจริง
            for i in $(seq 1 10); do
                sleep 0.5
                kill -0 "$pid" 2>/dev/null || break
            done
            if kill -0 "$pid" 2>/dev/null; then
                kill -9 "$pid" 2>/dev/null || true
                warn "$name (PID $pid) ถูก force kill"
            else
                info "หยุด $name (PID $pid) เรียบร้อย"
            fi
        else
            warn "$name PID $pid ไม่ได้รันอยู่แล้ว"
        fi
        rm -f "$pidfile"
    else
        warn "ไม่พบ PID file ของ $name — ลองค้นหาแบบ fallback..."
        # fallback: ค้นหาจาก process name
        local found=false
        case "$name" in
            "RAG server")
                pkill -f "uvicorn rag.main" 2>/dev/null && found=true ;;
            "ngrok")
                pkill -f "ngrok http" 2>/dev/null && found=true ;;
        esac
        $found && info "หยุด $name (fallback) เรียบร้อย" || warn "ไม่พบ $name process"
    fi
}

# ── Main ──────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}═══════════════════════════════════════════${NC}"
echo -e "${GREEN}   ThaiSook RAG — Shutting down...${NC}"
echo -e "${GREEN}═══════════════════════════════════════════${NC}"
echo ""

stop_pid "ngrok"      "$NGROK_PID"
stop_pid "RAG server" "$RAG_PID"

# ล้างไฟล์ชั่วคราว
rm -f "$PID_DIR/tunnel_url.txt"

echo ""
info "ระบบหยุดทำงานแล้ว"
echo ""
