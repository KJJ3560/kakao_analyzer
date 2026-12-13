"""카카오톡 대화 분석기 (Streamlit, 로컬 전용).

실행:
    venv\\Scripts\\python.exe -m streamlit run app.py

지원 파일:
    - CSV : Date, User, Message 컬럼 (main.py로 만든 messages.csv 등)
    - TXT : 카카오톡 '대화 내보내기' 원본 (PC/모바일 형식) -> main.py의 파서로 변환

업로드한 파일은 이 컴퓨터의 Streamlit 서버 메모리에서만 처리되며 디스크에 저장하거나 외부로 전송하지 않는다.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from main import parse_kakao_bytes

REQUIRED_COLUMNS = ["Date", "User", "Message"]
BAR_COLOR = "#257de0"  # 단일 시리즈 → 한 가지 색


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


def message_count_chart(stats: pd.DataFrame) -> go.Figure:
    """참여자별 메시지 수 가로 막대그래프 (많은 순으로 위에서부터)."""
    data = stats.sort_values("메시지수")  # 가로 막대는 아래→위로 그려지므로 오름차순
    fig = go.Figure(go.Bar(
        x=data["메시지수"],
        y=data["User"],
        orientation="h",
        marker=dict(color=BAR_COLOR),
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

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["User"] = df["User"].astype("string").str.strip()
    df["Message"] = df["Message"].fillna("").astype("string")
    return df


def main() -> None:
    st.set_page_config(page_title="카카오톡 대화 분석기", page_icon="💬", layout="wide")
    st.title("💬 카카오톡 대화 분석기")
    st.caption("카카오톡 대화 내보내기 TXT 파일 또는 Date, User, Message 컬럼이 있는 CSV 파일을 업로드하세요. "
               "데이터는 이 컴퓨터에서만 처리됩니다.")

    uploaded = st.file_uploader("대화 파일 업로드 (TXT / CSV)", type=["txt", "csv"])
    if uploaded is None:
        st.info("분석할 TXT 또는 CSV 파일을 업로드해 주세요.")
        return

    try:
        df = load_chat(uploaded.getvalue(), uploaded.name)
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        st.error(f"파일을 불러오지 못했습니다: {e}")
        return

    if df.empty:
        st.warning("파일에 메시지가 없습니다.")
        return

    bad_dates = int(df["Date"].isna().sum())
    if bad_dates:
        st.warning(f"날짜 형식을 해석하지 못한 행이 {bad_dates}개 있습니다.")

    # --- 요약 지표 --------------------------------------------------------
    users = df["User"].dropna()
    col1, col2, col3 = st.columns(3)
    col1.metric("전체 메시지 수", f"{len(df):,}개")
    col2.metric("대화 참여자 수", f"{users.nunique():,}명")
    if df["Date"].notna().any():
        col3.metric("대화 기간",
                    f"{df['Date'].min():%Y-%m-%d} ~ {df['Date'].max():%Y-%m-%d}")

    # --- 미리보기 ----------------------------------------------------------
    st.subheader("데이터 미리보기 (처음 10개 행)")
    st.dataframe(df.head(10), width="stretch", hide_index=True,
                 column_config={"Date": st.column_config.DatetimeColumn("Date", format="YYYY-MM-DD HH:mm")})

    # --- 참여자 목록 -------------------------------------------------------
    st.subheader("대화 참여자 목록")
    participants = (users.value_counts()
                    .rename_axis("User").reset_index(name="메시지 수"))
    st.dataframe(participants, width="stretch", hide_index=True)

    # --- 참여자별 통계 -----------------------------------------------------
    st.subheader("참여자별 통계")
    stats = user_stats(df)

    chart_col, table_col = st.columns([3, 2])
    with chart_col:
        st.markdown("**참여자별 메시지 수**")
        st.plotly_chart(message_count_chart(stats), width="stretch",
                        config={"displayModeBar": False})
    with table_col:
        st.markdown("**글자 수 · 평균 길이**")
        st.dataframe(
            stats, width="stretch", hide_index=True,
            column_config={
                "User": "참여자",
                "메시지수": st.column_config.NumberColumn("메시지 수", format="%d개"),
                "총글자수": st.column_config.ProgressColumn(
                    "총 글자 수", format="%d자", min_value=0,
                    max_value=int(stats["총글자수"].max()) or 1),
                "평균길이": st.column_config.NumberColumn("평균 메시지 길이", format="%.1f자"),
            },
        )
        st.caption("글자 수는 공백과 줄바꿈을 포함한 문자 수입니다.")

    # --- 가장 긴 메시지 ----------------------------------------------------
    lengths = df["Message"].str.len().fillna(0)
    longest = df.loc[lengths.idxmax()]
    st.subheader("가장 긴 메시지")
    c1, c2, c3 = st.columns(3)
    c1.metric("보낸 사람", str(longest["User"]))
    c2.metric("길이", f"{int(lengths.max()):,}자")
    if pd.notna(longest["Date"]):
        c3.metric("보낸 시각", f"{longest['Date']:%Y-%m-%d %H:%M}")
    with st.expander("메시지 내용 보기", expanded=False):
        st.text(str(longest["Message"]))

    # --- TXT를 올린 경우 CSV로 내려받기 ------------------------------------
    if Path(uploaded.name).suffix.lower() == ".txt":
        csv_bytes = (df.assign(Date=df["Date"].dt.strftime("%Y-%m-%d %H:%M"))
                     .to_csv(index=False).encode("utf-8-sig"))
        st.download_button("CSV로 내려받기 (Date, User, Message)", csv_bytes,
                           file_name=f"{Path(uploaded.name).stem}.csv", mime="text/csv")


if __name__ == "__main__":
    main()
