import face_recognition
import numpy as np
from PIL import Image, ImageDraw

def detect_faces(image: Image.Image) -> list:
    """检测图片中的所有人脸位置"""
    img_np = np.array(image)
    face_locations = face_recognition.face_locations(img_np)
    return face_locations

def get_face_encodings(image: Image.Image) -> list:
    """提取所有人脸的128维特征编码"""
    img_np = np.array(image)
    face_encodings = face_recognition.face_encodings(img_np)
    return face_encodings

def draw_face_boxes(image: Image.Image, face_locations: list) -> Image.Image:
    """在图片上绘制人脸框"""
    draw = ImageDraw.Draw(image)
    for (top, right, bottom, left) in face_locations:
        draw.rectangle(((left, top), (right, bottom)), outline="red", width=3)
    return image

def match_face(unknown_encoding: np.ndarray, known_encodings: list, known_names: list) -> str:
    """比对人脸特征，返回匹配姓名"""
    matches = face_recognition.compare_faces(known_encodings, unknown_encoding)
    name = "Unknown"
    face_distances = face_recognition.face_distance(known_encodings, unknown_encoding)
    best_match_index = np.argmin(face_distances)
    if matches[best_match_index]:
        name = known_names[best_match_index]
    return name