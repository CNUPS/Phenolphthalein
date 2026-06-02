import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

# 1. 페이지 기본 설정
st.set_page_config(page_title="탄산화 영역 측정기", layout="centered")
st.title("🧪 콘크리트 탄산화 (미탄산화 영역) 측정 AI")
st.write("페놀프탈레인 용액을 뿌린 콘크리트 단면 사진을 올려주세요.")

# 2. 모델 로드 함수 (캐싱을 통해 앱 속도 향상)
@st.cache_resource
def load_model():
    # TODO: 본인이 직접 학습시킨 YOLO 모델 파일명('best.pt')으로 변경하세요.
    # 현재는 오류를 막기 위해 기본 segmentation 모델을 임시로 넣었습니다.
    model = YOLO("yolov8n-seg.pt") 
    return model

model = load_model()

# 3. 이미지 업로드 UI
uploaded_file = st.file_uploader("이미지 업로드 (jpg, png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 이미지를 열고 화면에 표시
    image = Image.open(uploaded_file)
    image_np = np.array(image)
    
    st.subheader("📷 원본 이미지")
    st.image(image, use_column_width=True)

    # 4. 분석 버튼
    if st.button("분석 시작 (영역 계산)"):
        with st.spinner("AI가 분홍색 미탄산화 영역을 분석 중입니다..."):
            
            # YOLO 모델로 이미지 추론
            results = model(image)
            
            # 결과 이미지 시각화 (YOLO 자체 기능)
            res_plotted = results[0].plot()
            
            st.subheader("🔍 분석 결과")
            st.image(res_plotted, use_column_width=True, channels="BGR")

            # 5. 넓이(Area) 계산 로직
            # 마스크(영역)가 정상적으로 인식되었는지 확인
            if results[0].masks is not None:
                # 첫 번째 인식된 결과의 마스크 데이터 가져오기
                mask = results[0].masks.data[0].cpu().numpy()
                
                # 마스크의 픽셀 수 계산 (1인 픽셀이 분홍색 영역)
                pink_pixels = np.sum(mask > 0)
                
                # 전체 이미지의 픽셀 수 계산
                total_pixels = mask.shape[0] * mask.shape[1]
                
                # 비율 계산
                ratio = (pink_pixels / total_pixels) * 100
                
                st.success("분석이 완료되었습니다!")
                st.metric(label="분홍색 영역(미탄산화) 픽셀 비율", value=f"{ratio:.2f}%")
                st.info("💡 팁: 실제 면적(cm²)을 구하려면 사진을 찍을 때 기준이 되는 자(Scale)를 함께 찍어 픽셀당 실제 길이를 환산하는 로직을 추가하면 됩니다.")
                
            else:
                st.warning("이미지에서 분홍색 미탄산화 영역을 찾지 못했습니다.")
