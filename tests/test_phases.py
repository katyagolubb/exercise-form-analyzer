"""Проверка детекции фаз на основе высоты таза"""

import cv2
import numpy as np
from utils.mediapipe_utils import PoseEstimator
from utils.geometry import calculate_distance


def test_phase_detection(video_path):
    pose_estimator = PoseEstimator()
    cap = cv2.VideoCapture(video_path)

    hip_heights = []  # сохраняем высоту таза

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % 3 == 0:
            results, annotated = pose_estimator.process_frame(frame)

            if results.pose_landmarks:
                points = pose_estimator.extract_key_points(results.pose_landmarks)

                # Вычисляем высоту таза (средняя Y координата)
                left_hip_y = points['LEFT_HIP'].y
                right_hip_y = points['RIGHT_HIP'].y
                hip_height = (left_hip_y + right_hip_y) / 2
                hip_heights.append(hip_height)

                # Определяем фазу на основе высоты
                if len(hip_heights) > 5:
                    min_h = min(hip_heights)
                    max_h = max(hip_heights)
                    range_h = max_h - min_h

                    normalized_height = (hip_height - min_h) / range_h if range_h > 0 else 0.5

                    if normalized_height < 0.15:
                        phase = "🔴 BOTTOM (самая нижняя точка)"
                        color = (0, 0, 255)
                    elif normalized_height > 0.85:
                        phase = "🟢 TOP (верхняя точка)"
                        color = (0, 255, 0)
                    else:
                        phase = "🟡 MOVING (движение)"
                        color = (0, 255, 255)

                    cv2.putText(annotated, phase, (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.putText(annotated, f"Height: {normalized_height:.2f}",
                                (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow('Phase Detection', annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()

    # Выводим график высоты таза
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 4))
    plt.plot(hip_heights)
    plt.title("Высота таза во времени")
    plt.xlabel("Кадр")
    plt.ylabel("Высота (нормализованная Y)")
    plt.grid(True, alpha=0.3)

    # Отмечаем min и max
    if hip_heights:
        min_idx = np.argmin(hip_heights)
        max_idx = np.argmax(hip_heights)
        plt.scatter(min_idx, hip_heights[min_idx], color='red', s=100, label='Нижняя точка')
        plt.scatter(max_idx, hip_heights[max_idx], color='green', s=100, label='Верхняя точка')
        plt.legend()

    plt.show()


if __name__ == "__main__":
    test_phase_detection("data/videos/squat.mp4")