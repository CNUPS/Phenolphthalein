import streamlit as st
import cv2
import numpy as np
from PIL import Image

# 1. 페이지 설정
st.set_page_config(page_title="탄산화 영역 측정기", layout="centered")
st.title("🧪 콘크리트 미탄산화 영역 측정 (색상 인식)")
st.write("페놀프탈레인 용액이 반응한 분홍색 영역을 색상 차이로 분석합니다.")

# 2. 이미지 업로드
uploaded_file = st.file_uploader("이미지 업로드 (jpg, png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 이미지를 불러와서 OpenCV 처리를 위해 배열(numpy)로 변환
    image = Image.open(uploaded_file)
    image_np = np.array(image)
    
    # 3. 사이드바: 색상 조절 슬라이더 (조명에 따라 분홍색 기준이 다를 수 있으므로 추가)
    st.sidebar.header("🎨 분홍색 감지 감도 조절")
    st.sidebar.write("사진의 밝기에 따라 슬라이더를 조절해 분홍색 영역을 정확히 맞춰보세요.")
    
    # HSV에서 분홍색 계열의 일반적인 H(색상) 범위는 대략 140 ~ 170 입니다.
    h_min = st.sidebar.slider("최소 색상 (Hue Min)", 0, 179, 140)
    h_max = st.sidebar.slider("최대 색상 (Hue Max)", 0, 179, 175)
    s_min = st.sidebar.slider("최소 채도 (Saturation Min)", 0, 255, 50)
    v_min = st.sidebar.slider("최소 명도 (Value Min)", 0, 255, 50)

    # 4. 이미지 색상 변환 및 분홍색 영역 추출 (마스크 생성)
    # RGB 이미지를 HSV(색상, 채도, 명도) 공간으로 변환
    hsv_image = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
    
    # 슬라이더에서 설정한 값으로 분홍색 범위 지정
    lower_pink = np.array([h_min, s_min, v_min])
    upper_pink = np.array([h_max, 255, 255])
    
    # 해당 범위에 들어오는 색상만 흰색(255)으로 만들고 나머지는 검은색(0)으로 만드는 '마스크' 생성
    mask = cv2.inRange(hsv_image, lower_pink, upper_pink)
    
    # 원본 이미지에 마스크를 씌워 분홍색 부분만 추출된 결과 이미지 생성
    result_image = cv2.bitwise_and(image_np, image_np, mask=mask)

    # 5. 화면 분할하여 원본과 결과 비교하기
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📷 원본 이미지")
        st.image(image_np, use_column_width=True)
    with col2:
        st.subheader("🔍 감지된 분홍색 영역")
        st.image(result_image, use_column_width=True)

    # 6. 면적 비율 계산
    # 마스크에서 흰색(255) 픽셀의 개수를 세어 분홍색 영역의 넓이를 구함
    pink_pixels = cv2.countNonZero(mask)
    total_pixels = mask.shape[0] * mask.shape[1]
    
    ratio = (pink_pixels / total_pixels) * 100
    
    st.success("분석이 완료되었습니다!")
    st.metric(label="분홍색 영역(미탄산화) 픽셀 비율", value=f"{ratio:.2f}%")
