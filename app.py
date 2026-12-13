"""카카오톡 대화 분석기 (Streamlit, 로컬 전용).

실행:
    venv\\Scripts\\python.exe -m streamlit run app.py

지원 파일:
    - CSV : Date, User, Message 컬럼 (main.py로 만든 messages.csv 등)
    - TXT : 카카오톡 '대화 내보내기' 원본 (PC/모바일 형식) -> main.py의 파서로 변환

업로드한 파일은 이 컴퓨터의 Streamlit 서버 메모리에서만 처리되며 디스크에 저장하거나 외부로 전송하지 않는다.
"""

from __future__ import annotations

import html
import io
import platform
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from main import parse_kakao_bytes

REQUIRED_COLUMNS = ["Date", "User", "Message"]
BAR_COLOR = "#257de0"     # 단일 시리즈 → 한 가지 색 (시리즈 1)
SERIES2_COLOR = "#f47230"  # 두 시리즈 비교용 (시리즈 2)


# --- 단어 분석 ---------------------------------------------------------------
# 카카오톡 시스템 메시지 (메시지 전체가 이 형태면 분석에서 제외)
SYSTEM_MESSAGE = re.compile(
    r"^(?:사진(?: \d+장)?|이모티콘|동영상|음성메시지|파일: .*|삭제된 메시지입니다\.?"
    r"|(?:부재중 )?(?:보이스톡|페이스톡|그룹콜)(?: .*)?|통화시간 .*|송금.*|\(이모티콘\))$"
)
NUMBER_ONLY = re.compile(r"^[\d\s:.,\-]+$")             # 숫자만 (통화 시간 등)
URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WORD = re.compile(r"[가-힣]+|[A-Za-z]+")                 # 한글/영문 단어 (ㅋ·ㅎ 같은 자음은 제외됨)

# 간단한 조사 제거용 (긴 것부터 비교, 떼고 남은 말이 2글자 이상일 때만)
JOSA = sorted(["으로", "에서", "에게", "한테", "까지", "부터", "이랑", "처럼", "보다", "은요", "는요",
               "은", "는", "을", "를", "에", "로", "랑", "도"], key=len, reverse=True)
STOPWORDS = {"그리고", "그래서", "그런데", "근데", "하지만", "그럼", "이거", "저거", "그거", "이건",
             "그건", "저건", "있는", "있어", "하는", "하고", "해서", "the", "and", "you"}


# --- 참여자 색상 (대시보드 카드·막대 공통) --------------------------------------
# 검증된 범주형 팔레트 8색. 고정 순서로 배정하고 9번째부터는 회색(재사용·순환하지 않음).
PARTICIPANT_COLORS = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "dark":  ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
}
NEUTRAL_COLOR = "#8a8a8a"


def theme_mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def participant_colors(df: pd.DataFrame) -> dict[str, str]:
    """참여자 → 색. 대화에 처음 등장한 순서로 배정해서 필터·정렬이 바뀌어도 같은 사람은 같은 색."""
    palette = PARTICIPANT_COLORS[theme_mode()]
    order = pd.unique(df["User"].dropna().astype(str))
    return {u: (palette[i] if i < len(palette) else NEUTRAL_COLOR) for i, u in enumerate(order)}


def korean_font_path() -> str | None:
    """워드클라우드용 한글 폰트 경로. Windows=맑은 고딕(malgun.ttf), Mac=AppleGothic."""
    system = platform.system()
    if system == "Windows":
        candidates = [Path(r"C:\Windows\Fonts\malgun.ttf")]
    elif system == "Darwin":
        candidates = [Path("/System/Library/Fonts/Supplemental/AppleGothic.ttf"),
                      Path("/Library/Fonts/AppleGothic.ttf"),
                      Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")]
    else:  # Linux 등: 나눔고딕이 설치되어 있으면 사용
        candidates = [Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")]
    return next((str(p) for p in candidates if p.exists()), None)


def is_analyzable(msg: str) -> bool:
    """시스템 메시지·숫자만 있는 메시지·빈 메시지는 분석에서 제외."""
    text = msg.strip()
    return bool(text) and not SYSTEM_MESSAGE.match(text) and not NUMBER_ONLY.match(text)


def strip_josa(word: str) -> str:
    for j in JOSA:
        if word.endswith(j) and len(word) - len(j) >= 2:
            return word[: -len(j)]
    return word


def extract_words(msg: str, remove_josa: bool, stopwords: frozenset[str]) -> list[str]:
    text = URL.sub(" ", msg)
    words = []
    for w in WORD.findall(text):
        w = w.lower()
        if remove_josa and re.fullmatch(r"[가-힣]+", w):
            w = strip_josa(w)
        if len(w) >= 2 and w not in stopwords:   # 1글자 단어 제외
            words.append(w)
    return words


@st.cache_data(show_spinner="단어를 세는 중...")
def word_counts(df: pd.DataFrame, remove_josa: bool, stopwords: frozenset[str]):
    """전체 및 참여자별 단어 빈도 (Counter)."""
    usable = df[df["Message"].map(is_analyzable)]
    total: Counter = Counter()
    per_user: dict[str, Counter] = {}
    for user, msg in zip(usable["User"], usable["Message"]):
        words = extract_words(str(msg), remove_josa, stopwords)
        total.update(words)
        per_user.setdefault(str(user), Counter()).update(words)
    return total, per_user, len(df) - len(usable)


@st.cache_data(show_spinner="워드클라우드를 그리는 중...")
def make_wordcloud(freqs: tuple[tuple[str, int], ...], font_path: str):
    from wordcloud import WordCloud

    shades = ["#0d4f9e", "#1767c4", "#257de0", "#4a95ea", "#2f6db3"]  # 한 가지 색조의 명암

    def color_func(word, font_size, position, orientation, random_state=None, **kwargs):
        return shades[sum(map(ord, word)) % len(shades)]

    wc = WordCloud(font_path=font_path, width=1200, height=560, background_color="white",
                   max_words=150, prefer_horizontal=0.9, color_func=color_func, margin=4)
    return wc.generate_from_frequencies(dict(freqs)).to_image()


def laugh_stats(df: pd.DataFrame, char: str) -> pd.DataFrame:
    """참여자별로 char(ㅋ/ㅎ)가 포함된 메시지 수와 연속 길이 구간별 횟수."""
    labels = [char, char * 2, char * 3, f"{char * 4} 이상"]
    usable = df[df["Message"].map(is_analyzable)]
    runs = usable["Message"].map(lambda m: max((len(r) for r in re.findall(f"{char}+", str(m))), default=0))
    bucket = runs.map(lambda n: None if n == 0 else labels[min(n, 4) - 1])
    table = (pd.crosstab(usable["User"], bucket).reindex(columns=labels, fill_value=0)
             if bucket.notna().any() else pd.DataFrame(0, index=usable["User"].unique(), columns=labels))
    table = table.reindex(df["User"].dropna().unique(), fill_value=0)
    table.insert(0, "포함 메시지", table.sum(axis=1))
    per_user_total = usable.groupby("User").size().reindex(table.index, fill_value=0)
    table.insert(1, "비율(%)", (table["포함 메시지"] / per_user_total.replace(0, 1) * 100).round(1))
    table.index.name = "User"
    table.columns.name = None
    return table


def hbar_chart(labels: list[str], values: list[int], hover_unit: str = "번") -> go.Figure:
    """가로 막대그래프 (값이 큰 항목이 위로)."""
    labels, values = labels[::-1], values[::-1]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker=dict(color=BAR_COLOR),
        text=[f"{v:,}" for v in values], textposition="outside", cliponaxis=False,
        hovertemplate=f"<b>%{{y}}</b><br>%{{x:,}}{hover_unit}<extra></extra>",
    ))
    fig.update_layout(
        barcornerradius=4, bargap=0.3,
        height=max(220, 26 * len(labels) + 60),
        margin=dict(l=10, r=40, t=10, b=10),
        xaxis=dict(title=None, showgrid=True, zeroline=False, rangemode="tozero", tickformat=",d"),
        yaxis=dict(title=None, showgrid=False, type="category"),
        showlegend=False, hoverlabel=dict(align="left"),
    )
    return fig


def laugh_compare_chart(k: pd.DataFrame, h: pd.DataFrame) -> go.Figure:
    """참여자별 ㅋ / ㅎ 포함 메시지 수 비교 (묶음 막대)."""
    users = list(k.index)
    fig = go.Figure()
    for name, table, color in (("ㅋ 포함", k, BAR_COLOR), ("ㅎ 포함", h, SERIES2_COLOR)):
        vals = table["포함 메시지"].reindex(users, fill_value=0)
        fig.add_bar(
            name=name, x=users, y=vals, marker=dict(color=color),
            marker_line=dict(width=2, color="rgba(255,255,255,0)"),
            text=[f"{v:,}" for v in vals], textposition="outside", cliponaxis=False,
            customdata=table["비율(%)"].reindex(users, fill_value=0),
            hovertemplate=f"<b>%{{x}}</b><br>{name} 메시지 %{{y:,}}개 (%{{customdata}}%)<extra></extra>",
        )
    fig.update_layout(
        barmode="group", barcornerradius=4, bargap=0.3, bargroupgap=0.08, height=340,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=None, type="category", showgrid=False),
        yaxis=dict(title=None, showgrid=True, zeroline=False, rangemode="tozero", tickformat=",d"),
        hoverlabel=dict(align="left"),
    )
    return fig


def user_stats(df: pd.DataFrame) -> pd.DataFrame:
    """참여자별 메시지 수, 총 글자 수, 평균 메시지 길이 (글자 수 = 공백·줄바꿈 포함 문자 수)."""
    lengths = df["Message"].str.len().fillna(0).astype(int)
    stats = (df.assign(Length=lengths)
             .groupby("User", dropna=True)["Length"]
             .agg(메시지수="count", 총글자수="sum", 평균길이="mean")
             .sort_values("메시지수", ascending=False)
             .reset_index())
    stats["평균길이"] = stats["평균길이"].round(1)
    return stats


def message_count_chart(stats: pd.DataFrame, colors: dict[str, str] | None = None) -> go.Figure:
    """참여자별 메시지 수 가로 막대그래프 (많은 순으로 위에서부터).

    colors를 주면 참여자 카드와 같은 색으로 막대를 칠한다 (색 = 참여자, 순위와 무관).
    """
    data = stats.sort_values("메시지수")  # 가로 막대는 아래→위로 그려지므로 오름차순
    bar_colors = [colors.get(str(u), NEUTRAL_COLOR) for u in data["User"]] if colors else BAR_COLOR
    fig = go.Figure(go.Bar(
        x=data["메시지수"],
        y=data["User"],
        orientation="h",
        marker=dict(color=bar_colors),
        text=data["메시지수"].map(lambda v: f"{v:,}"),
        textposition="outside",
        cliponaxis=False,
        customdata=data[["총글자수", "평균길이"]],
        hovertemplate=("<b>%{y}</b><br>메시지 %{x:,}개<br>"
                       "총 %{customdata[0]:,}자 · 평균 %{customdata[1]:,.1f}자<extra></extra>"),
    ))
    fig.update_layout(
        barcornerradius=4,
        bargap=0.35,
        height=max(220, 56 * len(data) + 80),
        margin=dict(l=10, r=40, t=10, b=10),
        xaxis=dict(title=None, showgrid=True, gridwidth=1, zeroline=False,
                   rangemode="tozero", tickformat=",d"),
        yaxis=dict(title=None, showgrid=False),
        showlegend=False,
        hoverlabel=dict(align="left"),
    )
    return fig


# --- 시간 분석 ---------------------------------------------------------------
WEEKDAYS_KO = ["월", "화", "수", "목", "금", "토", "일"]  # pandas day_of_week: 0=월요일


def time_stats(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Date(datetime)로 시간대별(0~23시)·요일별(월~일)·월별 메시지 수를 센다. 빈 구간은 0."""
    dates = df["Date"].dropna()
    by_hour = dates.dt.hour.value_counts().reindex(range(24), fill_value=0).sort_index()
    by_weekday = dates.dt.day_of_week.value_counts().reindex(range(7), fill_value=0).sort_index()
    by_weekday.index = WEEKDAYS_KO
    months = dates.dt.to_period("M")
    full_range = pd.period_range(months.min(), months.max(), freq="M")
    by_month = months.value_counts().reindex(full_range, fill_value=0).sort_index()
    return by_hour, by_weekday, by_month


def peak_labels(counts: pd.Series, fmt) -> str:
    """최댓값인 구간(동률이면 모두)을 라벨로 만든다."""
    top = counts[counts == counts.max()]
    return ", ".join(fmt(k) for k in top.index)


def _base_layout(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        hoverlabel=dict(align="left"),
        yaxis=dict(title=None, showgrid=True, zeroline=False, rangemode="tozero", tickformat=",d"),
    )
    return fig


def column_chart(labels: list[str], values: pd.Series, hover_name: str) -> go.Figure:
    """세로 막대그래프 (시간대별·요일별 공용)."""
    total = int(values.sum()) or 1
    fig = go.Figure(go.Bar(
        x=labels,
        y=values.values,
        marker=dict(color=BAR_COLOR),
        customdata=(values.values / total * 100).round(1),
        hovertemplate=f"<b>%{{x}}{hover_name}</b><br>메시지 %{{y:,}}개 (%{{customdata}}%)<extra></extra>",
    ))
    fig.update_layout(barcornerradius=4, bargap=0.2,
                      xaxis=dict(title=None, type="category", showgrid=False))
    return _base_layout(fig)


def monthly_line_chart(by_month: pd.Series) -> go.Figure:
    labels = [f"{p.year}년 {p.month}월" for p in by_month.index]
    fig = go.Figure(go.Scatter(
        x=[p.to_timestamp() for p in by_month.index],
        y=by_month.values,
        mode="lines+markers",
        line=dict(color=BAR_COLOR, width=2),
        marker=dict(size=8, color=BAR_COLOR, line=dict(width=2, color="white")),
        customdata=labels,
        hovertemplate="<b>%{customdata}</b><br>메시지 %{y:,}개<extra></extra>",
    ))
    fig.update_layout(hovermode="x",
                      xaxis=dict(title=None, showgrid=False, tickformat="%Y년 %-m월",
                                 dtick="M1" if len(by_month) <= 12 else None))
    return _base_layout(fig)


# --- 답장 속도 분석 ----------------------------------------------------------
NEW_CONVERSATION = pd.Timedelta(hours=6)   # 이 이상 공백이면 새 대화 시작 → 답장으로 보지 않음
NO_REPLY = pd.Timedelta(hours=1)           # 이 이상 걸린 답장은 '읽씹'으로 카운트


def reply_events(df: pd.DataFrame) -> pd.DataFrame:
    """답장 이벤트 목록.

    - 시간순으로 정렬한 뒤, 직전 메시지와 보낸 사람이 다른 메시지를 '답장'으로 본다.
      (같은 사람이 연속으로 보낸 메시지는 답장이 아니므로 제외. 연속 메시지 묶음의
       마지막 메시지부터 상대가 답할 때까지의 시간을 잰다.)
    - 직전 메시지와 6시간 이상 떨어져 있으면 새로운 대화 시작으로 보고 제외한다.
    """
    d = df.dropna(subset=["Date", "User"]).sort_values("Date", kind="stable").reset_index(drop=True)
    prev_user = d["User"].shift()
    gap = d["Date"] - d["Date"].shift()
    is_reply = prev_user.notna() & (d["User"] != prev_user) & (gap < NEW_CONVERSATION)
    return pd.DataFrame({
        "Replier": d.loc[is_reply, "User"].astype(str),
        "RepliedTo": prev_user[is_reply].astype(str),
        "Date": d.loc[is_reply, "Date"],
        "Seconds": gap[is_reply].dt.total_seconds(),
    }).reset_index(drop=True)


def reply_summary(events: pd.DataFrame) -> pd.DataFrame:
    """참여자별 답장 횟수 · 평균/중앙값 답장 시간 · 1시간 이상 걸린 횟수."""
    g = events.groupby("Replier")["Seconds"]
    summary = pd.DataFrame({
        "답장 수": g.size(),
        "평균(초)": g.mean(),
        "중앙값(초)": g.median(),
        "읽씹(1시간+)": events.assign(late=events["Seconds"] >= NO_REPLY.total_seconds())
                                .groupby("Replier")["late"].sum().astype(int),
    }).sort_values("평균(초)")
    summary.index.name = "참여자"
    return summary


def fmt_duration(seconds: float) -> str:
    """초 → '1시간 2분 3초' 형태."""
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    parts = [f"{h}시간" if h else "", f"{m}분" if m else "", f"{sec}초" if sec or s == 0 else ""]
    return " ".join(p for p in parts if p)


def reply_speed_chart(summary: pd.DataFrame) -> go.Figure:
    """참여자별 평균 답장 시간 (분), 빠른 사람이 위로."""
    data = summary.iloc[::-1]   # 가로 막대는 아래→위로 그려지므로 뒤집기
    minutes = data["평균(초)"] / 60
    fig = go.Figure(go.Bar(
        x=minutes, y=data.index, orientation="h",
        marker=dict(color=BAR_COLOR),
        text=[fmt_duration(s) for s in data["평균(초)"]], textposition="outside", cliponaxis=False,
        customdata=list(zip([fmt_duration(s) for s in data["평균(초)"]],
                            [fmt_duration(s) for s in data["중앙값(초)"]], data["답장 수"])),
        hovertemplate=("<b>%{y}</b><br>평균 %{customdata[0]}<br>중앙값 %{customdata[1]}"
                       "<br>답장 %{customdata[2]}번<extra></extra>"),
    ))
    fig.update_layout(
        barcornerradius=4, bargap=0.35,
        height=max(220, 56 * len(data) + 80),
        margin=dict(l=10, r=90, t=10, b=10),
        xaxis=dict(title="평균 답장 시간 (분)", showgrid=True, zeroline=False, rangemode="tozero"),
        yaxis=dict(title=None, showgrid=False, type="category"),
        showlegend=False, hoverlabel=dict(align="left"),
    )
    return fig


def read_csv_any_encoding(data: bytes) -> pd.DataFrame:
    """UTF-8(BOM 포함) → CP949 순서로 시도해서 CSV를 읽는다."""
    last_error: Exception | None = None
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc)
        except UnicodeDecodeError as e:
            last_error = e
    raise ValueError("CSV 인코딩을 읽을 수 없습니다 (UTF-8 / CP949 지원).") from last_error


def load_csv(data: bytes) -> pd.DataFrame:
    df = read_csv_any_encoding(data)
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"필수 컬럼이 없습니다: {', '.join(missing)} (현재 컬럼: {', '.join(df.columns)})")
    return df[REQUIRED_COLUMNS].copy()


def load_txt(data: bytes) -> pd.DataFrame:
    df = parse_kakao_bytes(data)
    if df.empty:
        raise ValueError("카카오톡 대화 형식의 메시지를 찾지 못했습니다. "
                         "카카오톡 '대화 내보내기'로 저장한 TXT 파일인지 확인하세요.")
    return df


@st.cache_data(show_spinner="파일을 불러오는 중...")
def load_chat(data: bytes, file_name: str) -> pd.DataFrame:
    """확장자에 따라 CSV/TXT를 읽어서 Date, User, Message 형태로 통일한다."""
    suffix = Path(file_name).suffix.lower()
    if suffix == ".txt":
        df = load_txt(data)
    elif suffix == ".csv":
        df = load_csv(data)
    else:
        raise ValueError(f"지원하지 않는 파일 형식입니다: {suffix}")

    # Date 칼럼을 datetime으로 파싱 (행마다 형식이 달라도 처리, 실패한 값은 NaT)
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df["User"] = df["User"].astype("string").str.strip()
    df["Message"] = df["Message"].fillna("").astype("string")
    return df


CHART_CONFIG = {"displayModeBar": False}


DASHBOARD_CSS = """
<style>
/* 지표 카드: 은은한 파란 배경 + 왼쪽 강조선 (라이트/다크 모두 어울리도록 반투명) */
div[data-testid="stMetric"] {
    background: rgba(37, 125, 224, 0.06);
    border-left: 4px solid #257de0;
    border-radius: 10px;
    padding: 14px 16px 10px 16px;
}
div[data-testid="stMetricLabel"] p { font-size: 0.9rem; opacity: 0.8; }
/* 참여자 카드 */
.p-card-head { display: flex; align-items: center; gap: 10px; margin-bottom: 2px; }
.p-dot { width: 14px; height: 14px; border-radius: 50%; flex: none; }
.p-name { font-weight: 700; font-size: 1.05rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.p-rank { margin-left: auto; font-size: 0.8rem; opacity: 0.65; white-space: nowrap; }
.p-bar { height: 8px; border-radius: 4px; background: rgba(128, 128, 128, 0.18); overflow: hidden; margin: 6px 0 2px 0; }
.p-bar > div { height: 100%; border-radius: 4px; }
.p-share { font-size: 0.85rem; opacity: 0.75; margin-bottom: 10px; }
.p-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 12px; }
.p-stat-label { font-size: 0.8rem; opacity: 0.7; }
.p-stat-value { font-size: 1.35rem; font-weight: 600; line-height: 1.3; white-space: nowrap; }
.p-foot { font-size: 0.78rem; opacity: 0.6; margin-top: 10px; }
</style>
"""


def participant_card(rank: int, name: str, color: str, row: pd.Series, total: int,
                     first: pd.Timestamp, last: pd.Timestamp) -> None:
    """참여자 한 명의 카드: 이름(색 점) · 점유율 막대 · 메시지/평균 길이/총 글자/활동 일수."""
    share = row["메시지수"] / total * 100 if total else 0
    active = f"{(last.normalize() - first.normalize()).days + 1:,}일" if pd.notna(first) else "-"
    stats_html = "".join(
        f'<div><div class="p-stat-label">{label}</div><div class="p-stat-value">{value}</div></div>'
        for label, value in [("메시지", f"{int(row['메시지수']):,}개"),
                             ("평균 길이", f"{row['평균길이']:,.1f}자"),
                             ("총 글자 수", f"{int(row['총글자수']):,}자"),
                             ("활동 기간", active)])
    foot = (f'<div class="p-foot">첫 메시지 {first:%Y.%m.%d} · 마지막 {last:%Y.%m.%d}</div>'
            if pd.notna(first) else "")
    with st.container(border=True, height="stretch"):
        st.markdown(
            f'<div class="p-card-head"><span class="p-dot" style="background:{color}"></span>'
            f'<span class="p-name" title="{html.escape(name)}">{html.escape(name)}</span>'
            f'<span class="p-rank">{rank}위</span></div>'
            f'<div class="p-bar"><div style="width:{share:.1f}%;background:{color}"></div></div>'
            f'<div class="p-share">전체 메시지의 {share:.1f}%</div>'
            f'<div class="p-grid">{stats_html}</div>{foot}',
            unsafe_allow_html=True,
        )


# --- 탭 1: 기본 통계 (대시보드) ------------------------------------------------
def render_basic(df: pd.DataFrame) -> None:
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)

    users = df["User"].dropna().astype(str)
    dates = df["Date"].dropna()
    lengths = df["Message"].str.len().fillna(0)
    stats = user_stats(df)
    colors = participant_colors(df)

    # --- 주요 지표 카드 (1행: 규모 · 기간) ------------------------------------
    total = len(df)
    if not dates.empty:
        span_days = (dates.max().normalize() - dates.min().normalize()).days + 1
        active_days = dates.dt.normalize().nunique()
        per_day = dates.dt.date.value_counts()
        busiest_day, busiest_n = per_day.idxmax(), int(per_day.max())
    else:
        span_days = active_days = 0

    r1 = st.columns(4)
    kpi = dict(height="stretch")
    r1[0].metric("💬 전체 메시지", f"{total:,}개", **kpi)
    if span_days:
        r1[1].metric("📅 대화 기간", f"{span_days:,}일",
                     f"{dates.min():%Y.%m.%d} ~ {dates.max():%Y.%m.%d}", delta_color="off", delta_arrow="off", **kpi)
        r1[2].metric("📈 일평균 메시지", f"{total / span_days:,.1f}개",
                     f"대화한 날 기준 {total / active_days:,.1f}개", delta_color="off", delta_arrow="off", **kpi)
    else:
        r1[1].metric("📅 대화 기간", "-", **kpi)
        r1[2].metric("📈 일평균 메시지", "-", **kpi)
    r1[3].metric("👥 참여자", f"{users.nunique():,}명", **kpi)

    # --- 주요 지표 카드 (2행: 내용 · 활동) ------------------------------------
    r2 = st.columns(4)
    r2[0].metric("✍️ 총 글자 수", f"{int(lengths.sum()):,}자", **kpi)
    r2[1].metric("📏 평균 메시지 길이", f"{lengths.mean():,.1f}자",
                 f"중앙값 {lengths.median():,.0f}자", delta_color="off", delta_arrow="off", **kpi)
    if span_days:
        r2[2].metric("🔥 가장 활발한 날", f"{busiest_day.month}월 {busiest_day.day}일",
                     f"{busiest_n:,}개 메시지", delta_color="off", delta_arrow="off", **kpi)
        r2[3].metric("🗓️ 대화한 날", f"{active_days:,}일",
                     f"전체 기간의 {active_days / span_days * 100:.0f}%", delta_color="off", delta_arrow="off", **kpi)
    else:
        r2[2].metric("🔥 가장 활발한 날", "-", **kpi)
        r2[3].metric("🗓️ 대화한 날", "-", **kpi)

    # --- 참여자 카드 ----------------------------------------------------------
    st.subheader("👥 참여자별 통계")
    first_last = df.dropna(subset=["Date"]).groupby(df["User"].astype(str))["Date"].agg(["min", "max"])
    per_row = 4 if len(stats) >= 4 else max(len(stats), 1)
    for start in range(0, len(stats), per_row):
        cols = st.columns(per_row)
        for col, (i, row) in zip(cols, stats.iloc[start:start + per_row].iterrows()):
            name = str(row["User"])
            fl = first_last.loc[name] if name in first_last.index else pd.Series({"min": pd.NaT, "max": pd.NaT})
            with col:
                participant_card(i + 1, name, colors.get(name, NEUTRAL_COLOR), row, total, fl["min"], fl["max"])
    if len(colors) > len(PARTICIPANT_COLORS["light"]):
        st.caption("참여자가 8명을 넘어 9번째 참여자부터는 회색으로 표시합니다.")

    # --- 메시지 수 차트 · 상세 표 ---------------------------------------------
    chart_col, table_col = st.columns([3, 2])
    with chart_col:
        st.markdown("**참여자별 메시지 수**")
        st.plotly_chart(message_count_chart(stats, colors), width="stretch", config=CHART_CONFIG)
    with table_col:
        st.markdown("**상세 표**")
        st.dataframe(
            stats, width="stretch", hide_index=True,
            column_config={
                "User": "참여자",
                "메시지수": st.column_config.NumberColumn("메시지 수", format="%d개"),
                "총글자수": st.column_config.ProgressColumn(
                    "총 글자 수", format="%d자", min_value=0,
                    max_value=int(stats["총글자수"].max()) or 1, color=BAR_COLOR),
                "평균길이": st.column_config.NumberColumn("평균 길이", format="%.1f자"),
            },
        )
        st.caption("글자 수는 공백과 줄바꿈을 포함한 문자 수입니다.")

    # --- 가장 긴 메시지 · 미리보기 --------------------------------------------
    st.subheader("📏 가장 긴 메시지")
    longest = df.loc[lengths.idxmax()]
    c1, c2, c3 = st.columns(3)
    c1.metric("보낸 사람", str(longest["User"]))
    c2.metric("길이", f"{int(lengths.max()):,}자")
    if pd.notna(longest["Date"]):
        c3.metric("보낸 시각", f"{longest['Date']:%Y-%m-%d %H:%M}")
    with st.expander("메시지 내용 보기", expanded=False):
        st.text(str(longest["Message"]))

    with st.expander("🔍 데이터 미리보기 (처음 10개 행)", expanded=False):
        st.dataframe(df.head(10), width="stretch", hide_index=True,
                     column_config={"Date": st.column_config.DatetimeColumn("Date", format="YYYY-MM-DD HH:mm")})


# --- 탭 2: 시간 분석 ---------------------------------------------------------
def render_time(df: pd.DataFrame) -> None:
    if df["Date"].notna().sum() == 0:
        st.info("날짜를 해석할 수 있는 메시지가 없어 시간 분석을 할 수 없습니다.")
        return

    by_hour, by_weekday, by_month = time_stats(df)
    m1, m2 = st.columns(2)
    m1.metric("가장 활발한 시간대", peak_labels(by_hour, lambda h: f"{h}시"),
              f"{int(by_hour.max()):,}개 메시지", delta_color="off", delta_arrow="off")
    m2.metric("가장 활발한 요일", peak_labels(by_weekday, lambda d: f"{d}요일"),
              f"{int(by_weekday.max()):,}개 메시지", delta_color="off", delta_arrow="off")

    st.subheader("🕐 시간대별 메시지 분포 (0시~23시)")
    st.plotly_chart(column_chart([f"{h}시" for h in range(24)], by_hour, ""),
                    width="stretch", config=CHART_CONFIG)

    left, right = st.columns(2)
    with left:
        st.subheader("📅 요일별 메시지 분포")
        st.plotly_chart(column_chart(WEEKDAYS_KO, by_weekday, "요일"), width="stretch", config=CHART_CONFIG)
    with right:
        st.subheader("📈 월별 메시지 추이")
        st.plotly_chart(monthly_line_chart(by_month), width="stretch", config=CHART_CONFIG)
        if len(by_month) == 1:
            st.caption("대화 기간이 한 달 안이라 점 하나로 표시됩니다.")


# --- 탭 3: 단어 분석 ---------------------------------------------------------
def render_words(df: pd.DataFrame) -> None:
    with st.expander("⚙️ 단어 분석 설정", expanded=False):
        remove_josa = st.checkbox("조사 간단히 떼기 (예: 오늘도 → 오늘)", value=True)
        extra = st.text_input("추가로 제외할 단어 (쉼표로 구분)", placeholder="예: 진짜, 그냥")
    stopwords = frozenset(STOPWORDS | {w.strip().lower() for w in extra.split(",") if w.strip()})

    total_words, per_user_words, excluded = word_counts(df, remove_josa, stopwords)
    st.caption(f"1글자 단어, URL, 시스템 메시지(사진·이모티콘·동영상·보이스톡 등), 숫자만 있는 메시지는 "
               f"제외했습니다. 제외된 메시지: {excluded:,}개")

    if not total_words:
        st.info("분석할 단어가 없습니다.")
    else:
        st.subheader("🏆 전체 TOP 20 단어")
        top20 = total_words.most_common(20)
        st.plotly_chart(hbar_chart([w for w, _ in top20], [c for _, c in top20]),
                        width="stretch", config=CHART_CONFIG)

        st.subheader("🙋 참여자별 TOP 10 단어")
        users_sorted = [u for u, _ in Counter(df["User"].dropna().astype(str)).most_common()
                        if per_user_words.get(u)]
        for tab, user in zip(st.tabs(users_sorted), users_sorted):
            with tab:
                top10 = per_user_words[user].most_common(10)
                st.plotly_chart(hbar_chart([w for w, _ in top10], [c for _, c in top10]),
                                width="stretch", config=CHART_CONFIG, key=f"top10_{user}")

        st.subheader("☁️ 워드클라우드")
        font_path = korean_font_path()
        if font_path is None:
            st.warning("한글 폰트를 찾지 못해 워드클라우드를 만들 수 없습니다. "
                       "(Windows: malgun.ttf, Mac: AppleGothic)")
        else:
            st.image(make_wordcloud(tuple(total_words.most_common(150)), font_path), width="stretch")
            st.caption(f"폰트: {Path(font_path).name}")

    st.subheader("😂 ㅋ · ㅎ 사용 비교")
    k_table, h_table = laugh_stats(df, "ㅋ"), laugh_stats(df, "ㅎ")
    k1, k2 = st.columns(2)
    k1.metric("ㅋ 포함 메시지", f"{int(k_table['포함 메시지'].sum()):,}개")
    k2.metric("ㅎ 포함 메시지", f"{int(h_table['포함 메시지'].sum()):,}개")
    st.plotly_chart(laugh_compare_chart(k_table, h_table), width="stretch", config=CHART_CONFIG)
    st.caption("메시지 안에서 가장 길게 이어진 ㅋ/ㅎ 개수로 구분합니다. 비율은 각 참여자의 분석 대상 메시지 중 비율입니다.")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**ㅋ 길이별 횟수**")
        st.dataframe(k_table, width="stretch")
    with t2:
        st.markdown("**ㅎ 길이별 횟수**")
        st.dataframe(h_table, width="stretch")


# --- 탭 4: 답장 속도 ---------------------------------------------------------
def render_reply(df: pd.DataFrame) -> None:
    st.caption("직전 메시지와 보낸 사람이 다를 때를 '답장'으로 봅니다. 같은 사람의 연속 메시지는 제외하고, "
               "연속 메시지의 마지막 메시지부터 잽니다. 6시간 이상 공백 뒤의 메시지는 새 대화 시작으로 보고 제외합니다.")
    events = reply_events(df)
    if events.empty:
        st.info("답장으로 볼 수 있는 메시지가 없습니다.")
        return

    summary = reply_summary(events)
    participants_list = [str(u) for u in df["User"].dropna().value_counts().index]
    me = st.selectbox("🙋 나는 누구인가요?", participants_list,
                      help="선택한 사람이 상대방 메시지에 답장하기까지 걸린 시간을 봅니다.")
    mine = events[events["Replier"] == me]

    a1, a2, a3 = st.columns(3)
    if mine.empty:
        a1.metric("내 평균 답장 시간", "-")
    else:
        a1.metric("내 평균 답장 시간", fmt_duration(mine["Seconds"].mean()),
                  f"중앙값 {fmt_duration(mine['Seconds'].median())}", delta_color="off", delta_arrow="off")
    a2.metric("내 답장 횟수", f"{len(mine):,}번")
    a3.metric("내 읽씹 (1시간 이상)", f"{int((mine['Seconds'] >= NO_REPLY.total_seconds()).sum()):,}번")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("⏱️ 참여자별 평균 답장 시간")
        st.plotly_chart(reply_speed_chart(summary), width="stretch", config=CHART_CONFIG)
    with right:
        st.subheader("👀 답장 통계 · 읽씹")
        table = summary.assign(**{
            "평균": summary["평균(초)"].map(fmt_duration),
            "중앙값": summary["중앙값(초)"].map(fmt_duration),
        })[["답장 수", "평균", "중앙값", "읽씹(1시간+)"]]
        st.dataframe(table, width="stretch")
        st.caption("읽씹 = 1시간 이상 6시간 미만 걸린 답장 수 (6시간 이상은 새 대화로 봄)")

    st.subheader("🚀 가장 빠른 답장 TOP 5")
    top5 = events.nsmallest(5, "Seconds", keep="first")
    st.dataframe(pd.DataFrame({
        "순위": range(1, len(top5) + 1),
        "답장한 사람": top5["Replier"].values,
        "상대": top5["RepliedTo"].values,
        "보낸 시각": top5["Date"].dt.strftime("%Y-%m-%d %H:%M:%S").values,
        "걸린 시간(초)": top5["Seconds"].astype(int).values,
    }), width="stretch", hide_index=True)
    if (df["Date"].dropna().dt.second == 0).all():
        st.caption("이 파일의 시각은 분 단위로만 기록되어 있어, 걸린 시간은 60초 단위의 근삿값입니다 "
                   "(같은 분에 답하면 0초).")


HOW_TO_USE = """
1. 카카오톡 채팅방에서 **대화 내보내기**로 TXT 파일을 저장합니다.
   (또는 `Date, User, Message` 컬럼이 있는 CSV 파일을 준비합니다.)
2. 위의 업로드 칸에 파일을 끌어다 놓거나 **Browse files**를 누릅니다.
3. 오른쪽 화면의 탭을 눌러 결과를 확인합니다.
   - 📊 **기본 통계**: 메시지 수, 참여자별 개수·평균 길이
   - ⏰ **시간 분석**: 시간대별·요일별·월별 분포
   - 💬 **단어 분석**: 자주 쓰는 단어, 워드클라우드, ㅋ·ㅎ
   - ⚡ **답장 속도**: 평균 답장 시간, 읽씹 횟수

🔒 파일은 이 컴퓨터에서만 처리되며 저장하거나 외부로 보내지 않습니다.
"""


def sidebar_file_info(df: pd.DataFrame, file_name: str) -> None:
    """업로드된 파일의 기본 정보 (메시지 수, 참여자, 기간)."""
    st.subheader("📄 파일 정보")
    st.caption(file_name)
    counts = df["User"].dropna().astype(str).value_counts()
    c1, c2 = st.columns(2)
    c1.metric("메시지", f"{len(df):,}개")
    c2.metric("참여자", f"{len(counts):,}명")
    dates = df["Date"].dropna()
    if not dates.empty:
        st.markdown(f"**기간**  \n{dates.min():%Y-%m-%d} ~ {dates.max():%Y-%m-%d}  \n"
                    f"({(dates.max().normalize() - dates.min().normalize()).days + 1:,}일)")
    st.markdown("**참여자**")
    st.markdown("\n".join(f"- {name} · {n:,}개" for name, n in counts.items()))


def main() -> None:
    st.set_page_config(page_title="카카오톡 대화 분석기", page_icon="💬", layout="wide")

    # --- 사이드바: 제목 · 업로드 · 파일 정보 · 사용 방법 ----------------------
    with st.sidebar:
        st.title("💬 카카오톡 대화 분석기")
        st.caption("카카오톡 대화를 업로드하면 메시지 통계, 시간대, 자주 쓰는 단어, 답장 속도를 분석합니다.")
        uploaded = st.file_uploader("대화 파일 업로드 (CSV / TXT)", type=["csv", "txt"])

        df = None
        if uploaded is not None:
            try:
                df = load_chat(uploaded.getvalue(), uploaded.name)
            except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
                st.error(f"파일을 불러오지 못했습니다: {e}")
            else:
                if df.empty:
                    st.warning("파일에 메시지가 없습니다.")
                    df = None

        if df is not None:
            bad_dates = int(df["Date"].isna().sum())
            if bad_dates:
                st.warning(f"날짜 형식을 해석하지 못한 행이 {bad_dates}개 있습니다.")
            st.divider()
            sidebar_file_info(df, uploaded.name)
            if Path(uploaded.name).suffix.lower() == ".txt":
                csv_bytes = (df.assign(Date=df["Date"].dt.strftime("%Y-%m-%d %H:%M"))
                             .to_csv(index=False).encode("utf-8-sig"))
                st.download_button("📥 CSV로 내려받기", csv_bytes, width="stretch",
                                   file_name=f"{Path(uploaded.name).stem}.csv", mime="text/csv")

        st.divider()
        with st.expander("📖 사용 방법", expanded=df is None):
            st.markdown(HOW_TO_USE)

    # --- 메인 화면: 탭과 분석 결과만 ------------------------------------------
    if df is None:
        st.info("👈 왼쪽 사이드바에서 대화 파일을 업로드하면 분석 결과가 여기에 표시됩니다.")
        return

    tab_basic, tab_time, tab_words, tab_reply = st.tabs(
        ["📊 기본 통계", "⏰ 시간 분석", "💬 단어 분석", "⚡ 답장 속도"])
    with tab_basic:
        render_basic(df)
    with tab_time:
        render_time(df)
    with tab_words:
        render_words(df)
    with tab_reply:
        render_reply(df)


if __name__ == "__main__":
    main()
