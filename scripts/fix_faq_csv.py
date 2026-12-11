import re
import csv
from pathlib import Path

SRC = Path("data/raw/faq.csv")
BACKUP = Path("data/raw/faq_broken_backup.csv")
FIXED = Path("data/raw/faq_fixed.csv")

# Keep a backup before touching anything
BACKUP.write_text(SRC.read_text(encoding="utf-8"), encoding="utf-8")

lines = SRC.read_text(encoding="utf-8").splitlines()
header = lines[0]
out_rows = [header]

# Matches: id,<question part1>, "<question part2>?,<raw answer...>
pattern = re.compile(r'^(\d+),([^"]+),\s*"([^"]+?)\?,(.*)$')

fixed_count = 0
failed_lines = []

for i, line in enumerate(lines[1:], start=2):
    m = pattern.match(line)
    if m:
        row_id, q1, q2, rest = m.groups()
        question = f"{q1.strip()}, {q2.strip()}?"
        answer = rest.strip()
        # Strip a trailing stray quote if present, then re-wrap cleanly
        answer = answer.strip('"')
        # Escape any internal double quotes per CSV rules
        question_escaped = question.replace('"', '""')
        answer_escaped = answer.replace('"', '""')
        new_line = f'{row_id},"{question_escaped}","{answer_escaped}"'
        out_rows.append(new_line)
        fixed_count += 1
    else:
        out_rows.append(line)

FIXED.write_text("\n".join(out_rows) + "\n", encoding="utf-8")

print(f"Fixed {fixed_count} rows.")
print(f"Backup saved to {BACKUP}")
print(f"Fixed file saved to {FIXED}")

# Verify the fixed file parses cleanly
with open(FIXED, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
bad = [r for r in rows if None in r or len(r) != 3]
print(f"Total rows: {len(rows)}")
print(f"Still-broken rows: {len(bad)}")
for b in bad:
    print(b)