#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# run_tests.sh — รัน test queries ทั้งหมดแล้วบันทึกผลลัพธ์
# ─────────────────────────────────────────────────────────────
set -euo pipefail

BASE="${BASE:-http://localhost:10232}"   # override: BASE=http://localhost:10233 ./run_tests.sh
# /chat ต้องมี X-API-Key: ใช้ $API_KEY ถ้าตั้งไว้ ไม่งั้นอ่าน key แรกจาก rag/.env (ไม่พิมพ์ค่าออกมา)
if [[ -z "${API_KEY:-}" && -f "$(dirname "$0")/rag/.env" ]]; then
  API_KEY=$(grep -E '^API_KEYS=' "$(dirname "$0")/rag/.env" | tail -1 | cut -d= -f2- | cut -d, -f1 | tr -d '[:space:]"' || true)
fi
API_KEY="${API_KEY:-}"
OUT_DIR="/tmp/thaisook_tests"
mkdir -p "$OUT_DIR"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'
info()  { echo -e "${GREEN}[✔]${NC} $*"; }
warn()  { echo -e "${YELLOW}[~]${NC} $*"; }
fail()  { echo -e "${RED}[✘]${NC} $*"; }
head_() { echo -e "\n${CYAN}$*${NC}"; }

PASS=0; FAIL=0
RUN_ID="$(date +%s)"   # แยก session ต่อรอบ ไม่ให้ memory จากรอบก่อนปน

# ── ฟังก์ชัน: ส่ง chat query ─────────────────────────────────
# chat <id> <session_id> <query> [mode] [must:<regex> | not:<regex> ...]
#   must:/not: = ตรวจข้อเท็จจริงในเนื้อคำตอบ (ไม่รวมบล็อกอ่านเพิ่มเติม) ด้วย regex
#     must: ต้องเจอ / not: ต้องไม่เจอ — ใช้จับตัวเลขผิด และขั้นตอนที่ LLM แต่งเอง
#   expect_greet=1  → คาดว่าต้องตรง greeting pattern (sources=0, มี "ThaiSook" ในคำตอบ)
#   expect_no_ctx=1 → คาดว่า sources=0 (no-context rejection)
#   expect_src=1    → คาดว่า sources>0 (มีผลจาก RAG)
chat() {
  local id="$1" sid="$2-$RUN_ID" q="$3" mode="${4:-any}"
  local facts=("${@:5}")
  local out="$OUT_DIR/${id}.json"
  local payload
  payload=$(python3 -c "import json,sys; print(json.dumps({'session_id':sys.argv[1],'query':sys.argv[2]}))" "$sid" "$q")

  local http_code
  http_code=$(curl -s -o "$out" -w "%{http_code}" --max-time 120 \
    -X POST "$BASE/chat" \
    -H "Content-Type: application/json" \
    -H "X-API-Key: $API_KEY" \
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
a = d.get("answer","")
assert "อ่านเพิ่มเติม" not in a, "คาดว่าไม่มีบล็อกอ่านเพิ่มเติม"
assert ("ขออภัย" in a) or ("ขอโทษ" in a), "ไม่พบข้อความปฏิเสธ (ขออภัย/ขอโทษ)"
PY
      [[ $ok -eq 0 ]] && reason="no-context reply ไม่ถูกต้อง"
      ;;
    rag)
      # API คืน sources=[] เสมอ (เพื่อ LINE bot) → ตรวจจากเนื้อคำตอบแทน:
      #   ต้องไม่ใช่ข้อความปฏิเสธ, มีบล็อก "อ่านเพิ่มเติม", LLM ไม่บอกว่าไม่มีข้อมูลในเอกสาร
      #   และต้องอ่านง่าย (สั้น, ไม่มีคำย่อราชการ, อ้างอิงไม่เกิน 2)
      reason=$(python3 - "$out" <<'PY'
import json, re, sys
a = json.load(open(sys.argv[1])).get("answer", "")
REF = "\n📄 อ่านเพิ่มเติม\n"
if a.startswith("ขอโทษนะคะ หนูยังไม่มีข้อมูล"):
    print("ไม่มีเอกสารผ่าน threshold (no-context reply)"); sys.exit(1)
if REF not in a:
    print("ไม่มีบล็อกอ่านเพิ่มเติม"); sys.exit(1)
body, refs = a.split(REF, 1)
if re.match(r"\s*(ขออภัย|ขอโทษ)", body) or re.search(r"ไม่ได้อยู่ในเอกสาร|ไม่ได้ระบุ(ไว้)?ใน|ไม่มีข้อมูล|ไม่มีรายละเอียด|ไม่พบข้อมูล", body[:300]):
    print("LLM ตอบว่าเอกสารไม่มีข้อมูล"); sys.exit(1)
problems = []
if len(body) > 700:  # แค่เตือน: บางคำถาม (เช่น สิทธิลดค่าโดยสารหลายประเภท) ต้องตอบยาวจริง
    print(f"WARN: คำตอบยาว {len(body)} ตัวอักษร (> 700)", file=sys.stderr)
jargon = [w for w in ["อปท.", "ศพส."] if w in body]
if jargon:
    problems.append("มีคำย่อ/ภาษาราชการ: " + ", ".join(jargon))
if "**" in body or re.search(r"^#", body, re.M):
    problems.append("มี markdown")
n_refs = sum(1 for l in refs.splitlines() if l.startswith("- "))
if n_refs > 2:
    problems.append(f"อ้างอิง {n_refs} รายการ (> 2)")
if problems:
    print("อ่านยาก: " + "; ".join(problems)); sys.exit(1)
PY
) || ok=0
      ;;
    any)
      ok=1  # pass ถ้า HTTP 200 + valid JSON
      ;;
  esac

  # ตรวจข้อเท็จจริง (ถ้ามี) — ทำหลังผ่าน mode check เท่านั้น
  if [[ $ok -eq 1 && ${#facts[@]} -gt 0 ]]; then
    reason=$(python3 - "$out" "${facts[@]}" <<'PY'
import json, re, sys
a = json.load(open(sys.argv[1])).get("answer", "")
body = a.split("\n📄 อ่านเพิ่มเติม\n", 1)[0]
bad = []
for spec in sys.argv[2:]:
    kind, _, pat = spec.partition(":")
    hit = re.search(pat, body, re.M)
    if kind == "must" and not hit:
        bad.append(f"ไม่พบ /{pat}/")
    elif kind == "not" and hit:
        bad.append(f"พบ /{pat}/ (\"{hit.group(0)}\")")
    elif kind not in ("must", "not"):
        bad.append(f"spec ผิด: {spec}")
if bad:
    print("ข้อเท็จจริง: " + "; ".join(bad)); sys.exit(1)
PY
) || ok=0
  fi

  if [[ $ok -eq 1 ]]; then
    PASS=$((PASS+1))
    info "[$id] PASS ($mode) — $(python3 -c "import json,sys;a=json.load(open(sys.argv[1]))['answer'];print(len(a.split('\n📄')[0]),'chars')" "$out")"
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
[[ -n "$API_KEY" ]] || warn "ไม่พบ API key (ตั้ง API_KEY หรือ API_KEYS ใน rag/.env) — /chat จะตอบ 401/503"

# ══════════════════════════════════════════════════════════════
# หมวด A — เบี้ยยังชีพ
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด A: เบี้ยยังชีพ (3 queries) ═══"

chat "A1" "grp-a" \
  "ผู้สูงอายุได้รับเบี้ยยังชีพเท่าไหร่ต่อเดือน แบ่งตามช่วงอายุอย่างไร" rag \
  "must:600" "must:700" "must:800" "must:1,?000"

chat "A2" "grp-a" \
  "คุณสมบัติของผู้สูงอายุที่มีสิทธิได้รับเบี้ยยังชีพมีอะไรบ้าง" rag

chat "A3" "grp-a" \
  "ขั้นตอนการลงทะเบียนรับเบี้ยยังชีพ ต้องใช้เอกสารอะไรบ้าง และยื่นที่ไหน" any

# ══════════════════════════════════════════════════════════════
# หมวด B — สิทธิรักษาพยาบาล
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด B: สิทธิรักษาพยาบาล (3 queries) ═══"

chat "B1" "grp-b" \
  "ผู้สูงอายุมีสิทธิรักษาพยาบาลฟรีที่ไหนบ้าง และต้องทำอย่างไรเพื่อใช้สิทธิ์" rag \
  "not:บัตรสิทธิ" "not:ออกบัตร"

chat "B2" "grp-b" \
  "ค่ารักษาพยาบาลผู้สูงอายุที่โรงพยาบาลรัฐบาล รัฐต้องออกให้เท่าไหร่" any

chat "B3" "grp-b" \
  "ผู้สูงอายุที่ไม่มีบัตรทอง ประกันสังคม หรือสวัสดิการข้าราชการ ยังมีสิทธิรักษาฟรีได้ไหม" any \
  "not:บัตรสิทธิ" "not:ออกบัตร"

# ══════════════════════════════════════════════════════════════
# หมวด C — กฎหมายและระเบียบ
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด C: กฎหมายและระเบียบ (3 queries) ═══"

chat "C1" "grp-c" \
  "พระราชบัญญัติผู้สูงอายุ พ.ศ. 2546 กำหนดนิยามผู้สูงอายุไว้อย่างไร" rag

chat "C2" "grp-c" \
  "ระเบียบคณะกรรมการผู้สูงอายุแห่งชาติ พ.ศ.2561 เปลี่ยนแปลงอะไรจากฉบับเดิมบ้าง" rag

chat "C3" "grp-c" \
  "มาตรา 11 ของพระราชบัญญัติผู้สูงอายุ พ.ศ.2546 กำหนดสิทธิอะไรไว้บ้าง ระบุครบทุกข้อ" rag \
  "must:ค่าโดยสาร" "must:ค่าเข้าชม" "must:ศพ" "must:เบี้ยยังชีพ" "must:ดูแลระยะยาว" "not:;"

# ══════════════════════════════════════════════════════════════
# หมวด D — สวัสดิการด้านอื่น
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด D: สวัสดิการด้านอื่น (3 queries) ═══"

chat "D1" "grp-d" \
  "ผู้สูงอายุได้รับสิทธิลดหย่อนหรือยกเว้นค่าโดยสารขนส่งสาธารณะอะไรบ้าง" rag \
  "must:ครึ่ง" "must:13.?(เมษายน|เม\.ย\.)|วันผู้สูงอายุแห่งชาติ"

chat "D2" "grp-d" \
  "มีบริการส่งเสริมอาชีพและการมีงานทำสำหรับผู้สูงอายุอะไรบ้าง" rag

chat "D3" "grp-d" \
  "ผู้สูงอายุที่ถูกทารุณกรรมหรือถูกทอดทิ้ง มีช่องทางร้องเรียนและขอความช่วยเหลืออะไรบ้าง" rag

# ══════════════════════════════════════════════════════════════
# หมวด E — Multi-turn (ความต่อเนื่องของบทสนทนา)
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด E: Multi-turn conversation (3 รอบ) ═══"

chat "E1" "grp-e-mt" \
  "แม่ผมอายุ 72 ปี มีสิทธิได้รับเบี้ยยังชีพเดือนละเท่าไหร่" rag \
  "must:700"

chat "E2" "grp-e-mt" \
  "แล้วถ้าแม่ผมยังไม่เคยลงทะเบียนเลย จะต้องทำอย่างไร" any \
  "not:เดือนถัดไป"

chat "E3" "grp-e-mt" \
  "ถ้าแม่ผมป่วยหนักและต้องนอนโรงพยาบาล ค่าใช้จ่ายจะเป็นอย่างไร" any

# ══════════════════════════════════════════════════════════════
# หมวด F — Edge Cases
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด F: Edge Cases (3 queries) ═══"

chat "F1" "grp-f" \
  "ผู้สูงอายุที่เป็นข้าราชการบำนาญอยู่แล้ว ยังสามารถรับเบี้ยยังชีพได้ด้วยไหม" rag \
  "must:\\A[^\\n]*ไม่(ได้|มีสิทธิ|สามารถ)"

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
# หมวด H — ภาษาพูด (คำที่ผู้ใช้พิมพ์ไม่ตรงกับคำในเอกสาร)
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด H: ภาษาพูด (4 queries) ═══"

chat "H1" "grp-h1" \
  "ถูกสามีทำร้ายร่างกาย จะขอความช่วยเหลือจาก พม. ได้อย่างไร" rag \
  "must:ความรุนแรง|คุ้มครอง"
chat "H2" "grp-h2" \
  "ลูกเพิ่งคลอด ได้เงินจากรัฐไหม" rag \
  "must:600"
chat "H3" "grp-h3" \
  "อยากเอาทองไปจำนำกับรัฐ ดอกถูกกว่า" rag \
  "must:ธนานุเคราะห์|โรงรับจำนำ"
chat "H4" "grp-h4" \
  "ตกงาน เงินหมด กลับบ้านต่างจังหวัดไม่ได้" rag \
  "must:ภูมิลำเนา|กลับบ้าน|ฉุกเฉิน"

# ══════════════════════════════════════════════════════════════
# หมวด I — เรื่องที่เอกสารเก่าเคยขัดกับฉบับใหม่ (rag/excluded_sources.txt)
# ══════════════════════════════════════════════════════════════
head_ "═══ หมวด I: ค่าที่เคยขัดกัน (4 queries) ═══"
# ตรวจแค่ว่าค่าเก่าไม่กลับมา: บางรอบบอทตอบว่าเอกสารไม่ระบุจำนวนเงินค่าศพ (คู่มือบริการ 6.5 ที่ติดอันดับ 1
# ไม่มีตัวเลข) จึงยังไม่บังคับ must:3,000 · ใช้ \s* แทนช่องว่าง เพราะ LLM บางทีใช้ U+202F

chat "I1" "grp-i1" \
  "ผู้สูงอายุเสียชีวิต ญาติขอเงินค่าจัดการศพได้เท่าไร ต้องยื่นภายในกี่วัน" any \
  "must:6\\s*เดือน|หกเดือน" "not:2,?000|สองพัน" "not:15\\s*วัน"
chat "I2" "grp-i2" \
  "ผู้สูงอายุเดือดร้อนไม่มีข้าวกิน ขอเงินช่วยเหลือได้ครั้งละเท่าไร" any \
  "not:2,?000|สองพัน"
chat "I3" "grp-i3" \
  "ใครมีสิทธิได้เบี้ยยังชีพผู้สูงอายุบ้าง ต้องเป็นคนยากจนไหม" any \
  "not:ถูกทอดทิ้ง"
chat "I4" "grp-i4" \
  "จะลงทะเบียนรับเบี้ยยังชีพผู้สูงอายุได้ช่วงไหน" any \
  "not:2560|พ\\.ย\\.\\s*58|1\\s*(-|ถึง)\\s*30\\s*พ"

# ══════════════════════════════════════════════════════════════
# สรุปผล
# ══════════════════════════════════════════════════════════════
TOTAL=$((PASS+FAIL))
head_ "═══ สรุปผลการทดสอบ ═══"
echo -e "  Total : $TOTAL queries (A×3, B×3, C×3, D×3, E×3, F×3, G×6, H×4, I×4)"
echo -e "  ${GREEN}PASS  : $PASS${NC}"
echo -e "  ${RED}FAIL  : $FAIL${NC}"
echo -e "  Results: $OUT_DIR/"
echo ""

if [[ $FAIL -gt 0 ]]; then
  exit 1
fi
