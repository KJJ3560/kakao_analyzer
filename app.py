"""카카오톡 대화 분석기 (Streamlit, 로컬 전용).

실행:
    venv\\Scripts\\python.exe -m streamlit run app.py

업로드한 CSV는 이 컴퓨터의 Streamlit 서버 메모리에서만 처리되며 디스크에 저장하거나 외부로 전송하지 않는다.
CSV 구조: Date, User, Message
"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

REQUIRED_COLUMNS = ["Date", "User", "Message"]


def read_csv_any_encoding(data: bytes) -> pd.DataFrame:
    """UTF-8(BOM 포함) → CP949 순서로 시도해서 CSV를 읽는다."""
    last_error: Exception | None = None
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc)
        except UnicodeDecodeError as e:
            last_error = e
    raise ValueError("CSV 인코딩을 읽을 수 없습니다 (UTF-8 / CP949 지원).") from last_error


@st.cache_data(show_spinner="파일을 불러오는 중...")
def load_chat(data: bytes) -> pd.DataFrame:
    df = read_csv_any_encoding(data)
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"필수 컬럼이 없습니다: {', '.join(missing)} (현재 컬럼: {', '.join(df.columns)})")

    df = df[REQUIRED_COLUMNS].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["User"] = df["User"].astype("string").str.strip()
    df["Message"] = df["Message"].fillna("").astype("string")
    return df


def main() -> None:
    st.set_page_config(page_title="카카오톡 대화 분석기", page_icon="💬", layout="wide")
    st.title("💬 카카오톡 대화 분석기")
    st.caption("Date, User, Message 컬럼이 있는 CSV 파일을 업로드하세요. 데이터는 이 컴퓨터에서만 처리됩니다.")

    uploaded = st.file_uploader("CSV 파일 업로드", type=["csv"])
    if uploaded is None:
        st.info("분석할 CSV 파일을 업로드해 주세요.")
        return

    try:
        df = load_chat(uploaded.getvalue())
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        st.error(f"파일을 불러오지 못했습니다: {e}")
        return

    if df.empty:
        st.warning("CSV에 메시지가 없습니다.")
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


if __name__ == "__main__":
    main()
