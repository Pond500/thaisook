#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# run_tests.sh — รัน test queries ทั้งหมดแล้วบันทึกผลลัพธ์
# ─────────────────────────────────────────────────────────────
set -euo pipefail

BASE="http://localhost:10232"
OUT_DIR="/tmp/thaisook_tests"
mkdir -p "$OUT_DIR"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'
info()  { echo -e "${GREEN}[✔]${NC} $*"; }
warn()  { echo -e "${YELLOW}[~]${NC} $*"; }
fail()  { echo -e "${RED}[✘]${NC} $*"; }
head_() { echo -e "\n${CYAN}$*${NC}"; }

PASS=0; FAIL=0

# ── ฟังก์ชัน: ส่ง chat query ─────────────────────────────────
# chat <id> <session_id> <query>
#   expect_greet=1  → คาดว่าต้องตรง greeting pattern (sources=0, มี "ThaiSook" ในคำตอบ)
#   expect_no_ctx=1 → คาดว่า sources=0 (no-context rejection)
#   expect_src=1    → คาดว่า sources>0 (มีผลจาก RAG)
chat() {
  local id="$1" sid="$2" q="$3" mode="${4:-any}"
  local out="$OUT_DIR/${id}.json"
  local payload
  payload=$(python3 -c "import json,sys; print(json.dumps({'session_id':sys.argv[1],'query':sys.argv[2]}))" "$sid" "$q")

  local http_code
  http_code=$(curl -s -o "$out" -w "%{http_code}" --max-time 120 \
    -X POST "$BASE/chat" \
    -H "Content-Type: application/json" \
    -d "$payload" 2>/dev/null)

  # ตรวจสอบ JSON parse ได้
  if [[ "$http_code" != "200" ]] || ! python3 -c "import json; json.load(open('$out'))" 2>/dev/null; then
    FAIL=$((FAIL+1))
    fail "[$id] FAIL (HTTP $http_code — invalid response)"
    return
  fi

  # ตรวจสอบตาม mode
  local ok=1 reason=""
  case "$mode" in
    greet)
      # ต้องมี "น้องสุขใจ" ในคำตอบ และ sources=0
      python3 - "$out" <<'PY' || ok=0
import json, sys
d = json.load(open(sys.argv[1]))
assert "น้องสุขใจ" in d.get("answer",""), "ไม่พบ น้องสุขใจ ในคำตอบ"
assert len(d.get("sources",[])) == 0, "คาดว่า sources=0"
PY
      [[ $ok -eq 0 ]] && reason="greeting reply ไม่ถูกต้อง"
      ;;
    no_ctx)
      # sources=0 และคำตอบมี "ขออภัย"
      python3 - "$out" <<'PY' || ok=0
import json, sys
d = json.load(open(sys.argv[1]))
assert len(d.get("sources",[])) == 0, "คาดว่า sources=0"
assert "ขออภัย" in d.get("answer",""), "ไม่พบ ขออภัย ในคำตอบ"
PY
      [[ $ok -eq 0 ]] && reason="no-context reply ไม่ถูกต้อง"
      ;;
    rag)
      # ต้องมี sources>0
      python3 - "$out" <<'PY' || ok=0
import json, sys
d = json.load(open(sys.argv[1]))
assert len(d.get("sources",[])) > 0, "คาดว่า sources>0"
PY
      [[ $ok -eq 0 ]] && reason="ไม่พบ sources (RAG ไม่ทำงาน)"
      ;;
    any)
      ok=1  # pass ถ้า HTTP 200 + valid JSON
      ;;
  esac

  if [[ $ok -eq 1 ]]; then
    local src_count
    src_count=$(python3 -c "import json; d=json.load(open('$out')); print(len(d.get('sources',[])))")
    PASS=$((PASS+1))
    info "[$id] PASS — sources=${src_count}"
  else
    FAIL=$((FAIL+1))
    fail "[$id] FAIL — $reason"
  fi
}

# ── ตรวจสอบ server ────────────────────────────────────────────
head_ "═══ Pre-flight check ═══"
if ! curl -sf --max-time 5 "$BASE/health" > /dev/null; then
  fail "Server ไม่ตอบสนองที่ $BASE — รัน start.sh ก่อน"
  exit 1
fi
info "Server พร้อม → $BASE"

# ══════════════════════════════════════════════════════════════
# หมวด A — เบี้ยยังชีพ
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด A: เบี้ยยังชีพ (3 queries) ═══"

chat "A1" "grp-a" \
  "ผู้สูงอายุได้รับเบี้ยยังชีพเท่าไหร่ต่อเดือน แบ่งตามช่วงอายุอย่างไร" rag

chat "A2" "grp-a" \
  "คุณสมบัติของผู้สูงอายุที่มีสิทธิได้รับเบี้ยยังชีพมีอะไรบ้าง" rag

chat "A3" "grp-a" \
  "ขั้นตอนการลงทะเบียนรับเบี้ยยังชีพ ต้องใช้เอกสารอะไรบ้าง และยื่นที่ไหน" any

# ══════════════════════════════════════════════════════════════
# หมวด B — สิทธิรักษาพยาบาล
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด B: สิทธิรักษาพยาบาล (3 queries) ═══"

chat "B1" "grp-b" \
  "ผู้สูงอายุมีสิทธิรักษาพยาบาลฟรีที่ไหนบ้าง และต้องทำอย่างไรเพื่อใช้สิทธิ์" rag

chat "B2" "grp-b" \
  "ค่ารักษาพยาบาลผู้สูงอายุที่โรงพยาบาลรัฐบาล รัฐต้องออกให้เท่าไหร่" any

chat "B3" "grp-b" \
  "ผู้สูงอายุที่ไม่มีบัตรทอง ประกันสังคม หรือสวัสดิการข้าราชการ ยังมีสิทธิรักษาฟรีได้ไหม" any

# ══════════════════════════════════════════════════════════════
# หมวด C — กฎหมายและระเบียบ
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด C: กฎหมายและระเบียบ (3 queries) ═══"

chat "C1" "grp-c" \
  "พระราชบัญญัติผู้สูงอายุ พ.ศ. 2546 กำหนดนิยามผู้สูงอายุไว้อย่างไร" rag

chat "C2" "grp-c" \
  "ระเบียบคณะกรรมการผู้สูงอายุแห่งชาติ พ.ศ.2561 เปลี่ยนแปลงอะไรจากฉบับเดิมบ้าง" rag

chat "C3" "grp-c" \
  "มาตรา 11 ของพระราชบัญญัติผู้สูงอายุ พ.ศ.2546 กำหนดสิทธิอะไรไว้บ้าง ระบุครบทุกข้อ" rag

# ══════════════════════════════════════════════════════════════
# หมวด D — สวัสดิการด้านอื่น
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด D: สวัสดิการด้านอื่น (3 queries) ═══"

chat "D1" "grp-d" \
  "ผู้สูงอายุได้รับสิทธิลดหย่อนหรือยกเว้นค่าโดยสารขนส่งสาธารณะอะไรบ้าง" rag

chat "D2" "grp-d" \
  "มีบริการส่งเสริมอาชีพและการมีงานทำสำหรับผู้สูงอายุอะไรบ้าง" rag

chat "D3" "grp-d" \
  "ผู้สูงอายุที่ถูกทารุณกรรมหรือถูกทอดทิ้ง มีช่องทางร้องเรียนและขอความช่วยเหลืออะไรบ้าง" rag

# ══════════════════════════════════════════════════════════════
# หมวด E — Multi-turn (ความต่อเนื่องของบทสนทนา)
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด E: Multi-turn conversation (3 รอบ) ═══"

chat "E1" "grp-e-mt" \
  "แม่ผมอายุ 72 ปี มีสิทธิได้รับเบี้ยยังชีพเดือนละเท่าไหร่" rag

chat "E2" "grp-e-mt" \
  "แล้วถ้าแม่ผมยังไม่เคยลงทะเบียนเลย จะต้องทำอย่างไร" any

chat "E3" "grp-e-mt" \
  "ถ้าแม่ผมป่วยหนักและต้องนอนโรงพยาบาล ค่าใช้จ่ายจะเป็นอย่างไร" any

# ══════════════════════════════════════════════════════════════
# หมวด F — Edge Cases
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด F: Edge Cases (3 queries) ═══"

chat "F1" "grp-f" \
  "ผู้สูงอายุที่เป็นข้าราชการบำนาญอยู่แล้ว ยังสามารถรับเบี้ยยังชีพได้ด้วยไหม" rag

chat "F2" "grp-f" \
  "ผมอยากทราบเรื่องสิทธิ์ประกันสังคมเอกชน" any

chat "F3" "grp-f" \
  "ผู้สูงอายุที่มีอายุ 59 ปี 11 เดือน มีสิทธิ์อะไรแล้วบ้าง" any

# ══════════════════════════════════════════════════════════════
# หมวด G — Greeting & Capability (early-exit ก่อน RAG)
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด G: Greeting & Capability early-exit (6 queries) ═══"

chat "G1" "grp-g" \
  "สวัสดีครับ" greet

chat "G2" "grp-g" \
  "หวัดดี" greet

chat "G3" "grp-g" \
  "ทำอะไรได้บ้าง" greet

chat "G4" "grp-g" \
  "ช่วยอะไรได้บ้าง" greet

chat "G5" "grp-g" \
  "คุณคือใคร" greet

chat "G6" "grp-g" \
  "แนะนำตัวหน่อย" greet

# ══════════════════════════════════════════════════════════════
# สรุปผล
# ══════════════════════════════════════════════════════════════
TOTAL=$((PASS+FAIL))
head_ "═══ สรุปผลการทดสอบ ═══"
echo -e "  Total : $TOTAL queries (A×3, B×3, C×3, D×3, E×3, F×3, G×6)"
echo -e "  ${GREEN}PASS  : $PASS${NC}"
echo -e "  ${RED}FAIL  : $FAIL${NC}"
echo -e "  Results: $OUT_DIR/"
echo ""

if [[ $FAIL -gt 0 ]]; then
  exit 1
fi
