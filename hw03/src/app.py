import streamlit as st
from PIL import Image
from face_utils import detect_faces, get_face_encodings, draw_face_boxes, match_face
import numpy as np

# 页面配置
st.set_page_config(page_title="人脸识别 Demo", page_icon="👤")
st.title("👤 人脸识别 Web 应用")

# 初始化已知人脸库（示例）
known_face_encodings = []
known_face_names = []

# 示例：加载已知人脸（可替换为实际人脸库）
if "known_faces" not in st.session_state:
    st.session_state.known_faces = {
        "names": ["张三", "李四"],
        "encodings": []
    }

# 上传或选择图片
option = st.radio("选择图片来源", ["上传图片", "使用示例图片"])
if option == "上传图片":
    uploaded_file = st.file_uploader("上传图片", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file)
else:
    # 示例图片路径（需提前放入 data/ 目录）
    sample_img = Image.open("data/sample.jpg")
    image = sample_img

if "image" in locals():
    st.subheader("原始图片")
    st.image(image, use_column_width=True)

    # 人脸检测
    face_locations = detect_faces(image)
    face_encodings = get_face_encodings(image)

    st.subheader(f"检测到 {len(face_locations)} 张人脸")
    if face_locations:
        # 绘制人脸框
        img_with_boxes = draw_face_boxes(image.copy(), face_locations)
        st.image(img_with_boxes, use_column_width=True)

        # 识别结果展示
        st.subheader("识别结果")
        for i, encoding in enumerate(face_encodings):
            if st.session_state.known_faces["encodings"]:
                name = match_face(encoding, st.session_state.known_faces["encodings"], st.session_state.known_faces["names"])
            else:
                name = "Unknown"
            st.write(f"人脸 {i+1}: {name}")