#!/usr/bin/env python3
"""
line_richmenu.py — สร้าง/ติดตั้ง Rich Menu (เมนูถาวรใต้แชท) ของน้องสุขใจ

  # 1) วาดรูปเมนู (ต้องมีฟอนต์ไทย เช่น Sarabun จาก Google Fonts) → rag/line_assets/richmenu.png
  python3 -m rag.line_richmenu image --font-bold Sarabun-Bold.ttf --font-regular Sarabun-Regular.ttf

  # 2) ติดตั้งเมนูให้ทุกคน (ใช้ LINE_CHANNEL_ACCESS_TOKEN จาก rag/.env; ลบเมนูเดิมที่ชื่อเดียวกันก่อน)
  python3 -m rag.line_richmenu install

แก้ปุ่ม/คำถาม ได้ที่ BUTTONS ด้านล่าง แล้วรันทั้ง 2 ขั้นใหม่
"""
from __future__ import annotations

import argparse
from pathlib import Path

import httpx

from .config import LINE_CHANNEL_ACCESS_TOKEN

MENU_NAME = "nongsukjai-main"
IMAGE_PATH = Path(__file__).parent / "line_assets" / "richmenu.png"
W, H = 2500, 1686            # ขนาดใหญ่ (2 แถว) — ปุ่มใหญ่ กดง่ายสำหรับผู้สูงอายุ
COLS, ROWS = 3, 2

# (หัวข้อ, คำอธิบาย, action) — action แบบ message = ส่งคำถามแทนผู้ใช้
BUTTONS = [
    ("เบี้ยยังชีพ", "ได้เดือนละเท่าไหร่",
     {"type": "message", "text": "เบี้ยยังชีพผู้สูงอายุได้เดือนละเท่าไหร่ ต้องทำยังไง"}),
    ("รักษาพยาบาล", "สิทธิรักษาของผู้สูงอายุ",
     {"type": "message", "text": "ผู้สูงอายุมีสิทธิรักษาพยาบาลอะไรบ้าง"}),
    ("ลดค่าเดินทาง", "รถไฟ รถเมล์ เรือ",
     {"type": "message", "text": "ผู้สูงอายุได้ลดค่าโดยสารอะไรบ้าง"}),
    ("ช่วยค่างานศพ", "เงินช่วยจัดงานศพ",
     {"type": "message", "text": "เงินช่วยเหลือจัดงานศพผู้สูงอายุได้เท่าไหร่ ขอยังไง"}),
    ("ถูกทอดทิ้ง", "ถูกทำร้าย ขอความช่วยเหลือ",
     {"type": "message", "text": "ผู้สูงอายุถูกทอดทิ้งหรือถูกทำร้าย ขอความช่วยเหลือได้ที่ไหน"}),
    ("โทร 1300", "สายด่วน พม. 24 ชั่วโมง",
     {"type": "uri", "uri": "tel:1300"}),
]

_BG = "#F4F1EA"
_CARD = "#FFFFFF"
_PRIMARY = "#1B6E4F"
_ACCENT = "#C0392B"   # ปุ่มโทร
_SUB = "#555555"


def make_image(font_bold: str, font_regular: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (W, H), _BG)
    d = ImageDraw.Draw(img)
    def fit(text: str, path: str, size: int, max_w: int):
        # ย่อฟอนต์ทีละขั้นจนข้อความพอดีความกว้างการ์ด
        while size > 40:
            font = ImageFont.truetype(path, size)
            if d.textlength(text, font=font) <= max_w:
                return font
            size -= 6
        return ImageFont.truetype(path, size)

    cw, ch = W // COLS, H // ROWS
    pad = 24
    for i, (title, sub, action) in enumerate(BUTTONS):
        c, r = i % COLS, i // COLS
        x0, y0 = c * cw + pad, r * ch + pad
        x1, y1 = (c + 1) * cw - pad, (r + 1) * ch - pad
        is_call = action["type"] == "uri"
        d.rounded_rectangle((x0, y0, x1, y1), radius=48, fill=_ACCENT if is_call else _CARD,
                            outline=None if is_call else "#D9D4C7", width=4)
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        inner = (x1 - x0) - 100
        f_title = fit(title, font_bold, 140, inner)
        f_sub = fit(sub, font_regular, 72, inner)
        d.text((cx, cy - 40), title, font=f_title, fill="#FFFFFF" if is_call else _PRIMARY, anchor="ms")
        d.text((cx, cy + 90), sub, font=f_sub, fill="#FFFFFF" if is_call else _SUB, anchor="ms")
    IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    img.save(IMAGE_PATH, optimize=True)
    print(f"✅ {IMAGE_PATH} ({IMAGE_PATH.stat().st_size // 1024} KB)")


def _menu_body() -> dict:
    cw, ch = W // COLS, H // ROWS
    areas = []
    for i, (title, _sub, action) in enumerate(BUTTONS):
        c, r = i % COLS, i // COLS
        areas.append({
            "bounds": {"x": c * cw, "y": r * ch, "width": cw, "height": ch},
            "action": {**action, "label": title[:20]},
        })
    return {
        "size": {"width": W, "height": H},
        "selected": True,          # เปิดเมนูค้างไว้ตั้งแต่เข้าแชท
        "name": MENU_NAME,
        "chatBarText": "เมนู",
        "areas": areas,
    }


def install() -> None:
    if not LINE_CHANNEL_ACCESS_TOKEN:
        raise SystemExit("❌ ยังไม่ได้ตั้ง LINE_CHANNEL_ACCESS_TOKEN ใน rag/.env")
    if not IMAGE_PATH.exists():
        raise SystemExit(f"❌ ไม่พบ {IMAGE_PATH} — รันคำสั่ง image ก่อน")
    h = {"Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}"}
    with httpx.Client(timeout=30) as http:
        # ลบเมนูเดิมของเรา (ชื่อเดียวกัน) กันเมนูค้างสะสม
        old = http.get("https://api.line.me/v2/bot/richmenu/list", headers=h).raise_for_status().json()
        for m in old.get("richmenus", []):
            if m.get("name") == MENU_NAME:
                http.delete(f"https://api.line.me/v2/bot/richmenu/{m['richMenuId']}", headers=h).raise_for_status()
                print(f"  ลบเมนูเดิม {m['richMenuId']}")

        r = http.post("https://api.line.me/v2/bot/richmenu", headers=h, json=_menu_body())
        if r.status_code != 200:
            raise SystemExit(f"❌ สร้างเมนูไม่สำเร็จ: {r.status_code} {r.text}")
        menu_id = r.json()["richMenuId"]

        r = http.post(
            f"https://api-data.line.me/v2/bot/richmenu/{menu_id}/content",
            headers={**h, "Content-Type": "image/png"},
            content=IMAGE_PATH.read_bytes(),
        )
        if r.status_code != 200:
            raise SystemExit(f"❌ อัปโหลดรูปไม่สำเร็จ: {r.status_code} {r.text}")

        r = http.post(f"https://api.line.me/v2/bot/user/all/richmenu/{menu_id}", headers=h)
        if r.status_code != 200:
            raise SystemExit(f"❌ ตั้งเป็นเมนูหลักไม่สำเร็จ: {r.status_code} {r.text}")
    print(f"✅ ติดตั้ง Rich Menu แล้ว: {menu_id}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_img = sub.add_parser("image", help="วาดรูปเมนู")
    p_img.add_argument("--font-bold", required=True)
    p_img.add_argument("--font-regular", required=True)
    sub.add_parser("install", help="ติดตั้งเมนูผ่าน LINE API")
    args = ap.parse_args()
    if args.cmd == "image":
        make_image(args.font_bold, args.font_regular)
    else:
        install()


if __name__ == "__main__":
    main()
