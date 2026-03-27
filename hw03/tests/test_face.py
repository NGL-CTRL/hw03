# 导入依赖库
import cv2

def test_face_detection():
    """
    调用摄像头实时检测人脸
    """
    # 1. 加载OpenCV自带的人脸检测器（正面人脸）
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    # 2. 打开电脑默认摄像头(0=默认摄像头)
    cap = cv2.VideoCapture(0)
    
    # 判断摄像头是否成功打开
    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return

    print("人脸检测已启动，按 q 键退出")

    # 3. 循环读取摄像头画面
    while True:
        # 读取一帧画面
        ret, frame = cap.read()
        if not ret:
            print("无法读取摄像头画面")
            break

        # 4. 转为灰度图（人脸检测需要灰度图像）
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 5. 执行人脸检测
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,    # 缩放系数
            minNeighbors=5,     # 相邻检测次数
            minSize=(30, 30)    # 最小人脸尺寸
        )

        # 6. 在检测到的人脸上画矩形框
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # 7. 显示画面
        cv2.imshow("Face Detection Test", frame)

        # 按 q 键退出程序
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 8. 释放资源
    cap.release()
    cv2.destroyAllWindows()

# 主程序入口
if __name__ == "__main__":
    test_face_detection()