"""
spam_to_mlforge.py — Kaggle spam dataset ko MLForge-ready CSV mein badlo.

Kyun zaroori hai:
  MLForge mein abhi TF-IDF / text vectorization nahi hai. Agar raw `message`
  column upload karo ge to preprocessing usay categorical samajh kar OneHot
  encode karega — ~5,500 unique messages = ~5,500 dense features, jo
  8 GB RAM wali machine par bahut slow / heavy ho jayega.
  Ye script message se sirf NUMERIC features nikalta hai aur raw text
  hata deta hai, taake MLForge ka normal numeric pipeline chal sake.

Use (Windows / Mac / Linux — jahan Python + pandas ho):
  python spam_to_mlforge.py spam.csv
  python spam_to_mlforge.py spam.csv spam_mlforge_ready.csv

Input: Kaggle SMS Spam Collection jaisi file — columns `v1` (ham/spam)
  aur `v2` (message), ya `label` / `message`. `Unnamed:` wale khaali
  columns khud delete ho jayenge. Encoding utf-8 na chale to latin-1 try hoti hai.

Output: sirf numeric columns + target `label` (ham=0, spam=1):
  label, msg_len, word_count, avg_word_len, digit_count, digit_ratio,
  upper_count, upper_ratio, excl_count, quest_count, dollar_count,
  has_url, has_phone, spam_word_count

Phir MLForge mein: upload karo -> target `label`, task classification,
test_size 0.2, stratify ON -> train (pehle Logistic Regression).
Spam class ka recall aur F1 dekho — accuracy par bharosa na karna
(87% ham hain, bekaar model bhi 87% accuracy de dega).
"""
import re
import sys
from pathlib import Path

import pandas as pd

SPAM_WORDS = [
    "free", "win", "winner", "prize", "cash", "urgent", "claim",
    "offer", "congratulations", "txt", "call", "text", "award",
    "guaranteed", "bonus",
]
PHONE_RE = re.compile(r"\d{5,}")
URL_RE = re.compile(r"(https?://|www\.)", re.IGNORECASE)


def derive_features(msg: str) -> dict:
    msg = "" if msg is None else str(msg)
    words = msg.split()
    n_chars = len(msg)
    n_words = len(words)
    n_digits = sum(c.isdigit() for c in msg)
    n_upper = sum(c.isupper() for c in msg)
    n_alpha = sum(c.isalpha() for c in msg)
    low = msg.lower()
    return {
        "msg_len": n_chars,
        "word_count": n_words,
        "avg_word_len": round(sum(len(w) for w in words) / n_words, 2) if n_words else 0.0,
        "digit_count": n_digits,
        "digit_ratio": round(n_digits / n_chars, 4) if n_chars else 0.0,
        "upper_count": n_upper,
        "upper_ratio": round(n_upper / n_alpha, 4) if n_alpha else 0.0,
        "excl_count": msg.count("!"),
        "quest_count": msg.count("?"),
        "dollar_count": sum(msg.count(s) for s in ("$", "£", "€")),
        "has_url": 1 if URL_RE.search(msg) else 0,
        "has_phone": 1 if PHONE_RE.search(msg) else 0,
        "spam_word_count": sum(1 for w in SPAM_WORDS if w in re.findall(r"[a-z]+", low)),
    }


def main() -> int:
    if len(sys.argv) < 2:
        print("Use: python spam_to_mlforge.py spam.csv [output.csv]")
        return 2
    inp = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else inp.with_name("spam_mlforge_ready.csv")
    if not inp.exists():
        print(f"File nahi mili: {inp}")
        return 1

    df = None
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(inp, encoding=enc, on_bad_lines="skip")
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        print("CSV read nahi ho rahi — encoding issue hai.")
        return 1

    # Unnamed: wale khaali columns hatao, column naam normalize karo
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df.columns = [str(c).strip().lower() for c in df.columns]

    label_col = next((c for c in ("v1", "label", "category", "class") if c in df.columns), None)
    msg_col = next((c for c in ("v2", "message", "text", "sms", "msg") if c in df.columns), None)
    if label_col is None or msg_col is None:
        if len(df.columns) >= 2:
            label_col, msg_col = df.columns[0], df.columns[1]
        else:
            print(f"Columns samajh nahi aaye: {list(df.columns)} — v1/v2 ya label/message chahiye.")
            return 1

    df = df[[label_col, msg_col]].rename(columns={label_col: "label", msg_col: "message"})
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam", "0", "1"])]
    df = df.dropna(subset=["message"])
    df["message"] = df["message"].astype(str)
    df = df.drop_duplicates(subset=["message"])
    df["label"] = df["label"].map({"ham": 0, "spam": 1, "0": 0, "1": 1}).astype(int)

    feats = pd.DataFrame([derive_features(m) for m in df["message"]])
    ready = pd.concat([df["label"].reset_index(drop=True), feats], axis=1)
    ready.to_csv(out, index=False)

    print(f"Input rows: {len(df)}  ->  Output: {out} ({len(ready)} rows, {len(ready.columns)} columns)")
    print(f"ham (0): {(ready['label'] == 0).sum()}, spam (1): {(ready['label'] == 1).sum()}")
    print(f"Columns: {', '.join(ready.columns)}")
    print("Ab is file ko MLForge mein upload karo — target: label, task: classification, stratify ON.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
