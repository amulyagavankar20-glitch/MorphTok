"""Mark splits one word at a time. Saves after every answer; run again to resume."""
import argparse, csv, os
from pathlib import Path

HELP = """Type the word with a space where it splits:   kar ta
  Enter = no split     s = skip (name or unsure)     b = back     q = quit"""

def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet", type=Path, nargs="?", default=Path("data/gold/gold_test.csv"))
    args = ap.parse_args()
    with open(args.sheet, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    print(HELP)
    i = next((n for n, r in enumerate(rows) if not r["split"]), len(rows))
    while i < len(rows):
        word = rows[i]["word"]
        answer = input(f"[{i + 1}/{len(rows)}] {word} > ").strip().lower()
        if answer == "q":
            break
        if answer == "b":
            i = max(i - 1, 0)
            continue
        if answer == "s":
            split = "skip"
        else:
            parts = answer.replace("|", " ").split() or [word]
            if "".join(parts) != word:
                print(f"  those parts do not spell '{word}', try again")
                continue
            split = "|".join(parts)
        rows[i]["split"] = split
        save(args.sheet, rows)
        i += 1
    done = sum(bool(r["split"]) for r in rows)
    print(f"{done} of {len(rows)} marked, saved in {args.sheet}")

if __name__ == "__main__":
    main()
