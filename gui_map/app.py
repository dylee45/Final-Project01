import sys
import math
from pathlib import Path

import streamlit as st
import folium
from streamlit_folium import st_folium
from PIL import Image, ImageOps, UnidentifiedImageError

# Streamlit executes this file from gui_map, while project modules live one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analysis import analyze_image, resolve_weights
from src.detection import RampSegmentation, load_model


@st.cache_resource
def cached_model(path, modified_time):
    return load_model(path)


def extract_gps(source):
    try:
        gps = source.getexif().get_ifd(34853)
        def coordinate(value, ref, allowed):
            if isinstance(ref, bytes):
                ref = ref.decode("ascii")
            if ref not in allowed or len(value) != 3:
                raise ValueError("Invalid GPS")
            d, m, sec = map(float, value)
            if not (d >= 0 and 0 <= m < 60 and 0 <= sec < 60):
                raise ValueError("Invalid GPS")
            return (d + m / 60 + sec / 3600) * (-1 if ref in ("S", "W") else 1)
        lat = coordinate(gps[2], gps[1], ("N", "S"))
        lon = coordinate(gps[4], gps[3], ("E", "W"))
        if math.isfinite(lat) and math.isfinite(lon) and abs(lat) <= 90 and abs(lon) <= 180:
            return lat, lon
    except (KeyError, TypeError, ValueError, ZeroDivisionError, AttributeError, OSError, OverflowError):
        pass
    return None


def reset_photo():
    clear_analysis()
    st.session_state.photo_location = None
    st.session_state.location_source = None
    st.session_state.gps_checked = False
    st.session_state.map_revision = st.session_state.get("map_revision", 0) + 1


def clear_analysis():
    st.session_state.analysis_result = None

# --------------------------------------------------
# 1. 페이지 설정
# --------------------------------------------------

st.set_page_config(
    page_title="휠체어 통행 환경 분석",
    page_icon="♿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# 2. CSS 디자인
# --------------------------------------------------

st.markdown("""
<style>

/* 전체 배경 */
.stApp {
    background-color: #F6F8F5;
}

/* 기본 글씨 */
html, body {
    font-family: 'Pretendard', sans-serif;
    color: #263B33;
}

/* Streamlit 기본 헤더 아래에 충분한 공간 확보 */
.block-container {
    padding-top: 5rem !important;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* 제목 */
.main-title {
    font-size: 38px;
    font-weight: 750;
    color: #263B33;
    margin-bottom: 12px;
}

/* 부제목 */
.subtitle {
    font-size: 16px;
    color: #71847A;
    margin-bottom: 30px;
}

/* 카드 제목 */
.card-title {
    font-size: 21px;
    font-weight: 700;
    color: #263B33;
    margin-bottom: 20px;
}

/* 버튼 */
.stButton > button {
    background-color: #3D6B54;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #2F5945;
    color: white;
}

/* 파일 업로드 */
[data-testid="stFileUploader"] {
    border-radius: 10px;
}

/* 입력창 */
.stTextInput input {
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. Session State 초기화
# --------------------------------------------------

for key, default in {"photo_location": None, "location_source": None, "gps_checked": False, "map_revision": 0, "upload_revision": 0}.items():
    if key not in st.session_state:
        st.session_state[key] = default

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "map_results" not in st.session_state:
    st.session_state.map_results = {}


# --------------------------------------------------
# 4. 상단 헤더
# --------------------------------------------------

header_left, header_right = st.columns([8, 1])

with header_left:

    st.caption("사진으로 살펴보는 이동 환경")

    st.markdown(
        '<div class="main-title">어떤 길인지, 먼저 확인하세요.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        '사진을 업로드하고 접근성 정보를 확인해 보세요.'
        '</div>',
        unsafe_allow_html=True
    )

with header_right:

    if st.button("처음부터"):
        reset_photo()
        st.session_state.upload_revision += 1
        st.rerun()


# --------------------------------------------------
# 5. 메인 화면 (왼쪽 / 오른쪽)
# --------------------------------------------------

left, right = st.columns([1, 1.2], gap="large")


# ==================================================
# 왼쪽 : 이미지 분석
# ==================================================

with left:
    with st.container(border=True):
        st.markdown("### 현장 사진")
        uploaded_file = st.file_uploader(
            "분석할 사진을 업로드하세요.",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            on_change=reset_photo,
            key=f"photo_{st.session_state.upload_revision}",
        )
        image = None
        if uploaded_file is None:
            st.info("분석할 사진을 업로드해 주세요.")
        else:
            try:
                with Image.open(uploaded_file) as source:
                    if not st.session_state.gps_checked:
                        st.session_state.photo_location = extract_gps(source)
                        st.session_state.location_source = "GPS" if st.session_state.photo_location is not None else None
                        st.session_state.gps_checked = True
                    image = ImageOps.exif_transpose(source).convert("RGB")
            except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
                st.error("사진을 열 수 없습니다. 다른 사진을 업로드해 주세요.")
            if image is not None:
                st.image(image, caption=uploaded_file.name, width="stretch")

        # 자동 분석 설정 (기존 팀원 테스트 설정)
        weights = "runs/detect/ramp_final/weights/best.pt"
        ground_weights = "runs/segment/ramp_seg/weights/best.pt"
        ramp_segment_weights = "runs/segment/ramp_combined_e100/weights/best.pt"
        ramp_confidence = 0.20
        spread_samples = True
        fov = 60.0
        use_limit = True
        # 임시 프로젝트 기준: 1:12 경사에 해당하는 약 4.76도
        limit = 4.76
        st.caption(f"자동 분석 설정 적용 · 프로젝트 경사 기준 {limit:.2f}° (임시)")

        if st.button(
            "사진 분석 실행",
            disabled=image is None or (use_limit and limit is None)
            or bool(ramp_segment_weights and not ground_weights),
            width="stretch",
        ):
            clear_analysis()
            try:
                with st.spinner("사진에서 경사로와 기준 바닥을 찾는 중입니다."):
                    path = resolve_weights(weights)
                    model = cached_model(str(path), path.stat().st_mtime_ns)
                    ground_model = None
                    if ground_weights:
                        ground_path = resolve_weights(ground_weights)
                        ground_model = cached_model(str(ground_path), ground_path.stat().st_mtime_ns)
                    ramp_segment_model = None
                    if ramp_segment_weights:
                        ramp_segment_path = resolve_weights(ramp_segment_weights)
                        ramp_segment_model = RampSegmentation(
                            cached_model(str(ramp_segment_path), ramp_segment_path.stat().st_mtime_ns),
                            ramp_confidence,
                        )
                    st.session_state.analysis_result = analyze_image(
                        image, model, fov, limit,
                        ground_model=ground_model, ramp_segment_model=ramp_segment_model,
                        spread_samples=spread_samples,
                    )
            except Exception as error:
                st.error(f"사진 분석을 마치지 못했습니다. {error}")

        result = st.session_state.analysis_result
        if result is not None:
            st.divider()
            st.markdown("### 분석 결과")

            status = result["status"]
            reason = result["reason"]
            ramps = result["ramps"]

            if (
                status == "확인 필요"
                and reason == "일부 또는 전체 경사로의 각도를 추정할 수 없습니다."
                and ramps
                and all(
                    ramp["angle"] is not None
                    or ramp.get("reference_angle") is not None
                    for ramp in ramps
                )
            ):
                st.write("**경사각 추정 완료**")
            else:
                st.write(f"**{status}** · {reason}")

            st.image(
                result["preview"],
                caption="YOLO 탐지 및 자동 표본",
                width="stretch",
            )
            if any(
                ramp["angle"] is not None
                or ramp.get("reference_angle") is not None
                for ramp in ramps
            ):
                st.caption("하늘색 점은 경사로, 주황색 점은 기준 바닥에 사용한 표본입니다.")

            for index, ramp in enumerate(ramps, start=1):
                angle = ramp["angle"]
                if angle is None:
                    angle = ramp.get("reference_angle")

                if angle is None:
                    st.warning(f"경사로 {index} 추정 불가 · {ramp['reason']}")
                else:
                    st.write(f"경사로 {index} 추정 경사각 · {angle:.2f}°")

            if result["detections"]:
                st.caption("탐지 객체 · " + ", ".join(
                    f"{obj['class_name']} ({obj['confidence']:.0%})"
                    for obj in result["detections"]
                ))

with right:
    with st.container(border=True):
        st.markdown("### 촬영 위치")
        location = st.session_state.photo_location
        if image is None:
            st.caption("사진을 업로드하면 GPS 정보를 확인합니다.")
        elif st.session_state.location_source == "GPS":
            st.success("사진의 GPS 정보를 자동으로 추출했습니다. 실제 경사로 위치인지 확인해 주세요.")
        elif location is None:
            st.warning("GPS 정보가 없습니다. 지도에서 촬영 위치를 선택해 주세요.")
        else:
            st.caption("지도에서 선택한 촬영 위치입니다.")
        m = folium.Map(location=location or (36.659727, 126.896189), zoom_start=16)
        if location is not None and location not in st.session_state.map_results:
            folium.Marker(
                location=location, tooltip="선택한 촬영 위치",
                icon=folium.Icon(color="blue", icon="info-sign"),
            ).add_to(m)
        colors = {
            "경사 기준 이내": "green",
            "경사 기준 초과": "orange",
            "장애물 확인 필요": "red",
            "확인 필요": "gray",
        }
        for coords, saved in st.session_state.map_results.items():
            folium.Marker(
                location=coords,
                tooltip=saved["status"],
                popup=" · ".join([saved["status"], *saved["angles"]]),
                icon=folium.Icon(color=colors.get(saved["status"], "gray"), icon="info-sign"),
            ).add_to(m)

        map_data = st_folium(
            m, height=450, use_container_width=True,
            key=f"map_{st.session_state.map_revision}",
            returned_objects=["last_clicked"],
        )
        if image is not None and map_data and map_data.get("last_clicked"):
            click = map_data["last_clicked"]
            coords = (click["lat"], click["lng"])
            if coords != location:
                st.session_state.photo_location = coords
                st.session_state.location_source = "manual"
                st.session_state.map_revision += 1
                st.rerun()

        if location is not None:
            st.caption(f"촬영 위치 · {location[0]:.6f}, {location[1]:.6f}")
        if st.button("지도에 분석 결과 표시", disabled=result is None or location is None or image is None, width="stretch"):
            st.session_state.map_results[location] = {
                "status": result["status"],
                "angles": [
                    f"경사로 {index} {ramp['angle']:.2f}°" if ramp["angle"] is not None
                    else (f"경사로 {index} 참고 경사각 {ramp['reference_angle']:.2f}°" if ramp.get("reference_angle") is not None else f"경사로 {index} 추정 불가")
                    for index, ramp in enumerate(result["ramps"], start=1)
                ],
            }
            st.rerun()
