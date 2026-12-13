"""카카오톡 대화 TXT -> CSV 변환 및 메시지 수 분석 (로컬 전용, 외부 전송 없음).

사용법:
    venv\\Scripts\\python.exe main.py [대화.txt]

입력 파일을 생략하면 폴더 안의 KakaoTalk_*.txt 중 가장 최근 파일을 사용한다.
원본 TXT는 읽기 전용으로 열며 수정하지 않는다.

출력:
    messages.csv  : Date, User, Message
    analysis.csv  : Category, Key, Count   (Category = date / user / hour)
"""

from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MESSAGES_CSV = BASE_DIR / "messages.csv"
ANALYSIS_CSV = BASE_DIR / "analysis.csv"

# --- PC(Windows) 내보내기 형식 ---------------------------------------------
# --------------- 2026년 12월 11일 금요일 ---------------
PC_DATE = re.compile(r"^-+\s*(\d{4})년 (\d{1,2})월 (\d{1,2})일 \S*요일\s*-+$")
# [이름] [오전 5:15] 메시지
PC_MSG = re.compile(r"^\[(?P<user>.+?)\] \[(?P<ampm>오전|오후) (?P<h>\d{1,2}):(?P<m>\d{2})\] ?(?P<msg>.*)$")

# --- 모바일 내보내기 형식 (대비용) -------------------------------------------
# 2026. 12. 11. 오전 5:15, 이름 : 메시지          (Android)
# 2026년 12월 11일 오전 5:15, 이름 : 메시지        (Android 일부)
MOBILE_MSG = re.compile(
    r"^(?P<y>\d{4})(?:\.|년) ?(?P<mo>\d{1,2})(?:\.|월) ?(?P<d>\d{1,2})(?:\.|일) "
    r"(?P<ampm>오전|오후) (?P<h>\d{1,2}):(?P<m>\d{2}), (?P<user>.+?) : (?P<msg>.*)$"
)


def to_24h(ampm: str, hour: int) -> int:
    hour %= 12
    return hour + 12 if ampm == "오후" else hour


def detect_encoding(path: Path) -> str:
    return detect_encoding_bytes(path.read_bytes())


def detect_encoding_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp949", "utf-16"):
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    raise ValueError("인코딩을 판별할 수 없습니다 (UTF-8 / CP949 / UTF-16 지원).")


def parse_kakao(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()  # 읽기 전용
    return parse_kakao_text(raw.decode(detect_encoding_bytes(raw)))


def parse_kakao_bytes(raw: bytes) -> pd.DataFrame:
    """업로드된 TXT 바이트를 파싱한다 (Streamlit 앱에서 사용)."""
    return parse_kakao_text(raw.decode(detect_encoding_bytes(raw)))


def parse_kakao_text(text: str) -> pd.DataFrame:
    lines = text.splitlines()

    records: list[dict] = []
    current_date: tuple[int, int, int] | None = None
    header_done = False  # 첫 날짜 구분선/메시지 전의 머리말(제목·저장일)은 무시

    for line in lines:
        if m := PC_DATE.match(line):
            current_date = tuple(int(x) for x in m.groups())
            header_done = True
            continue

        m = PC_MSG.match(line)
        if m and current_date:
            y, mo, d = current_date
            dt = datetime(y, mo, d, to_24h(m["ampm"], int(m["h"])), int(m["m"]))
            records.append({"Date": dt, "User": m["user"], "Message": m["msg"]})
            header_done = True
            continue

        m = MOBILE_MSG.match(line)
        if m:
            dt = datetime(int(m["y"]), int(m["mo"]), int(m["d"]),
                          to_24h(m["ampm"], int(m["h"])), int(m["m"]))
            records.append({"Date": dt, "User": m["user"], "Message": m["msg"]})
            header_done = True
            continue

        # 그 외의 줄: 직전 메시지의 이어지는 줄(여러 줄 메시지)
        if header_done and records:
            records[-1]["Message"] += "\n" + line

    df = pd.DataFrame(records, columns=["Date", "User", "Message"])
    if not df.empty:
        df["Message"] = df["Message"].str.rstrip()
    return df


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    by_date = df.groupby(df["Date"].dt.strftime("%Y-%m-%d")).size()
    by_user = df.groupby("User").size().sort_values(ascending=False)
    by_hour = (df.groupby(df["Date"].dt.hour).size()
               .reindex(range(24), fill_value=0))
    by_hour.index = [f"{h:02d}" for h in by_hour.index]

    parts = []
    for name, s in (("date", by_date), ("user", by_user), ("hour", by_hour)):
        parts.append(pd.DataFrame({"Category": name, "Key": s.index.astype(str), "Count": s.values}))
    return pd.concat(parts, ignore_index=True)


def find_input() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).resolve()
    candidates = sorted(BASE_DIR.glob("KakaoTalk_*.txt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        sys.exit("KakaoTalk_*.txt 파일을 찾을 수 없습니다.")
    return candidates[-1]


def main() -> None:
    src = find_input()
    df = parse_kakao(src)
    if df.empty:
        sys.exit("메시지를 하나도 파싱하지 못했습니다. 파일 형식을 확인하세요.")

    out = df.copy()
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d %H:%M")
    # Excel에서 한글이 깨지지 않도록 BOM 포함 UTF-8로 저장
    out.to_csv(MESSAGES_CSV, index=False, encoding="utf-8-sig")
    analyze(df).to_csv(ANALYSIS_CSV, index=False, encoding="utf-8-sig")

    print(f"입력: {src.name} ({detect_encoding(src)})")
    print(f"메시지 {len(df)}건, 참여자 {df['User'].nunique()}명, "
          f"기간 {df['Date'].min():%Y-%m-%d} ~ {df['Date'].max():%Y-%m-%d}")
    print(f"저장: {MESSAGES_CSV.name}, {ANALYSIS_CSV.name}")


if __name__ == "__main__":
    main()
