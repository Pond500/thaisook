#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# start.sh — เริ่มระบบ ThaiSook RAG API + ngrok tunnel
# ─────────────────────────────────────────────────────────────
set -euo pipefail

# ── Config ───────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT=10232
VENV="$SCRIPT_DIR/.venv/bin/python3"
RAG_LOG="/tmp/rag_server.log"
NGROK_LOG="/tmp/ngrok_rag.log"
PID_DIR="/tmp/thaisook"
RAG_PID="$PID_DIR/rag.pid"
NGROK_PID="$PID_DIR/ngrok.pid"
NGROK_API="http://localhost:4040/api/tunnels"

# ── สี ───────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${GREEN}[✔]${NC} $*"; }
warn()  { echo -e "${YELLOW}[!]${NC} $*"; }
error() { echo -e "${RED}[✘]${NC} $*"; }

# ── ตรวจสอบ process เก่า ──────────────────────────────────────
check_existing() {
    if [[ -f "$RAG_PID" ]] && kill -0 "$(cat "$RAG_PID")" 2>/dev/null; then
        warn "RAG server กำลังรันอยู่แล้ว (PID $(cat "$RAG_PID")) — ใช้ stop.sh ก่อน"
        exit 1
    fi
    if [[ -f "$NGROK_PID" ]] && kill -0 "$(cat "$NGROK_PID")" 2>/dev/null; then
        warn "ngrok กำลังรันอยู่แล้ว (PID $(cat "$NGROK_PID")) — ใช้ stop.sh ก่อน"
        exit 1
    fi
}

# ── เริ่ม RAG server ──────────────────────────────────────────
start_rag() {
    info "กำลังเริ่ม RAG API server (port $PORT)..."
    mkdir -p "$PID_DIR"
    cd "$SCRIPT_DIR"
    nohup "$VENV" -m uvicorn rag.main:app \
        --host 0.0.0.0 \
        --port "$PORT" \
        > "$RAG_LOG" 2>&1 &
    echo $! > "$RAG_PID"
    info "RAG server PID: $(cat "$RAG_PID")  |  log: $RAG_LOG"

    # รอ health check
    echo -n "   รอ server พร้อม"
    for i in $(seq 1 30); do
        sleep 1
        echo -n "."
        if curl -sf "http://localhost:$PORT/health" > /dev/null 2>&1; then
            echo ""
            info "Server พร้อมแล้ว → http://localhost:$PORT"
            return 0
        fi
    done
    echo ""
    error "Server ไม่ตอบสนองใน 30 วินาที — ดู log: $RAG_LOG"
    exit 1
}

# ── เริ่ม ngrok ───────────────────────────────────────────────
start_ngrok() {
    info "กำลังเริ่ม ngrok tunnel (port $PORT)..."
    nohup ngrok http "$PORT" --log=stdout \
        > "$NGROK_LOG" 2>&1 &
    echo $! > "$NGROK_PID"
    info "ngrok PID: $(cat "$NGROK_PID")  |  log: $NGROK_LOG"

    # รอ tunnel URL
    echo -n "   รอ tunnel พร้อม"
    for i in $(seq 1 20); do
        sleep 1
        echo -n "."
        TUNNEL_URL=$(curl -sf "$NGROK_API" 2>/dev/null \
            | python3 -c "import sys,json; t=json.load(sys.stdin)['tunnels']; \
              urls=[x['public_url'] for x in t if x['public_url'].startswith('https')]; \
              print(urls[0] if urls else '')" 2>/dev/null || true)
        if [[ -n "$TUNNEL_URL" ]]; then
            echo ""
            info "ngrok tunnel → ${GREEN}${TUNNEL_URL}${NC}"
            echo "$TUNNEL_URL" > "$PID_DIR/tunnel_url.txt"
            return 0
        fi
    done
    echo ""
    warn "ngrok tunnel URL ยังไม่พร้อม — ดูได้ที่ http://localhost:4040"
}

# ── สรุป ──────────────────────────────────────────────────────
print_summary() {
    echo ""
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}  ThaiSook RAG API พร้อมใช้งานแล้ว  🎉${NC}"
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "  Local API  : http://localhost:$PORT"
    if [[ -f "$PID_DIR/tunnel_url.txt" ]]; then
        echo -e "  Public URL : $(cat "$PID_DIR/tunnel_url.txt")"
    fi
    echo -e "  ngrok UI   : http://localhost:4040"
    echo -e "  API docs   : http://localhost:$PORT/docs"
    echo -e "  RAG log    : $RAG_LOG"
    echo -e "  JSONL log  : $SCRIPT_DIR/rag/logs/rag_requests.jsonl"
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
}

# ── Main ──────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}═══════════════════════════════════════════${NC}"
echo -e "${GREEN}   ThaiSook RAG — Starting up...${NC}"
echo -e "${GREEN}═══════════════════════════════════════════${NC}"
echo ""

check_existing
start_rag
start_ngrok
print_summary
