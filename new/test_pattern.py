import re

with open("../คู่มือรายการบริการสิทธิสวัสดิการเพื่อการตรวจสอบสิทธิและสวัสดิการ.txt", "r", encoding="utf-8") as f:
    lines = f.readlines()

service_pattern = re.compile(r'^([1-6]\.\d+)\s+([^<]+)$')

for line in lines:
    line = line.strip()
    match = service_pattern.match(line)
    if match:
        print(match.group(1), match.group(2))
