"""
Простой тест: загружаем видео, извлекаем углы, смотрим что получилось
БЕЗ DTW, просто проверяем что всё работает
"""

import cv2
import json
import numpy as np
from utils.mediapipe_utils import PoseEstimator
from utils.geometry import calculate_angle


class SimplePoseAnalyzer:
    def __init__(self):
        self.pose_estimator = PoseEstimator()

    def analyze_video(self, video_path):
        """Анализирует видео и выводит углы"""
        cap = cv2.VideoCapture(video_path)

        all_angles = []  # сохраняем все углы по кадрам

        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Обрабатываем каждый 3-й кадр (не перегружаем)
            if frame_count % 3 == 0:
                results, annotated_frame = self.pose_estimator.process_frame(frame)

                if results.pose_landmarks:
                    # Извлекаем ключевые точки
                    points = self.pose_estimator.extract_key_points(results.pose_landmarks)

                    # Вычисляем углы
                    angles = {}

                    # Левый коленный угол (бедро-колено-голеностоп)
                    if all(k in points for k in ['LEFT_HIP', 'LEFT_KNEE', 'LEFT_ANKLE']):
                        angles['left_knee'] = calculate_angle(
                            points['LEFT_HIP'],
                            points['LEFT_KNEE'],
                            points['LEFT_ANKLE']
                        )
                        angles['right_knee'] = calculate_angle(
                            points['RIGHT_HIP'],
                            points['RIGHT_KNEE'],
                            points['RIGHT_ANKLE']
                        )
                        angles['avg_knee'] = (angles['left_knee'] + angles['right_knee']) / 2

                    # Тазобедренный угол (колено-таз-плечо) - контроль спины
                    if all(k in points for k in ['LEFT_KNEE', 'LEFT_HIP', 'LEFT_SHOULDER']):
                        angles['left_hip'] = calculate_angle(
                            points['LEFT_KNEE'],
                            points['LEFT_HIP'],
                            points['LEFT_SHOULDER']
                        )
                        angles['right_hip'] = calculate_angle(
                            points['RIGHT_KNEE'],
                            points['RIGHT_HIP'],
                            points['RIGHT_SHOULDER']
                        )
                        angles['avg_hip'] = (angles['left_hip'] + angles['right_hip']) / 2

                    all_angles.append({
                        'frame': frame_count,
                        'knee_angle': angles.get('avg_knee', 0),
                        'hip_angle': angles.get('avg_hip', 0),
                        'asymmetry': abs(angles.get('left_knee', 0) - angles.get('right_knee', 0))
                    })

                    # Рисуем углы на кадре для визуализации
                    cv2.putText(annotated_frame,
                                f"Knee: {angles.get('avg_knee', 0):.0f}°",
                                (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(annotated_frame,
                                f"Hip: {angles.get('avg_hip', 0):.0f}°",
                                (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Показываем видео
                cv2.imshow('Pose Analysis', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            frame_count += 1

        cap.release()
        cv2.destroyAllWindows()

        # Выводим статистику
        if all_angles:
            knee_vals = [a['knee_angle'] for a in all_angles if a['knee_angle'] > 0]
            print(f"\n📊 Статистика по {len(all_angles)} кадрам:")
            print(f"   Минимальный угол колена (глубина): {min(knee_vals):.1f}°")
            print(f"   Максимальный угол колена (выпрямление): {max(knee_vals):.1f}°")
            print(f"   Средний угол колена: {np.mean(knee_vals):.1f}°")
            print(f"   Средняя асимметрия коленей: {np.mean([a['asymmetry'] for a in all_angles]):.1f}°")

        return all_angles


# Запуск теста
if __name__ == "__main__":
    analyzer = SimplePoseAnalyzer()

    # Укажите путь к вашему тестовому видео
    video_path = "data/videos/prised.mp4"  # <- ЗАМЕНИТЕ НА ВАШЕ ВИДЕО

    print("🎥 Анализирую видео...")
    angles = analyzer.analyze_video(video_path)