"""
main.py — Анализ видео с отображением углов и фаз упражнения в реальном времени

Запуск:
    python main.py
    python main.py --video data/videos/squat.mp4
    python main.py --video data/videos/squat.mp4 --save_json results.json
"""

import cv2
import json
import argparse
import numpy as np
from utils.mediapipe_utils import PoseEstimator
from utils.geometry import calculate_angle
from phase_detector import PhaseDetector


# Цвет подписи для каждой фазы
PHASE_COLORS = {
    'TOP':        (0, 255, 0),    # зелёный
    'BOTTOM':     (0, 0, 255),    # красный
    'ECCENTRIC':  (0, 165, 255),  # оранжевый
    'CONCENTRIC': (255, 255, 0),  # голубой
    'HOLD':       (200, 200, 200),# серый
}


class PoseAnalyzer:
    def __init__(self):
        self.pose_estimator = PoseEstimator()
        self.phase_detector = PhaseDetector()

    def analyze_video(self, video_path: str, save_json: str = None):
        """
        Анализирует видео: извлекает углы суставов и определяет фазы упражнения.

        Args:
            video_path : путь к видеофайлу
            save_json  : путь для сохранения результатов (опционально)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Не удалось открыть видео: {video_path}")
            return []

        all_frames = []
        frame_count = 0

        print(f"🎥 Анализирую: {video_path}")
        print("   Нажмите Q для выхода\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Обрабатываем каждый 3-й кадр
            if frame_count % 3 == 0:
                results, annotated = self.pose_estimator.process_frame(frame)

                if results.pose_landmarks:
                    points = self.pose_estimator.extract_key_points(results.pose_landmarks)
                    angles = self._calculate_angles(points)

                    # Определяем фазу по высоте таза
                    left_hip_y  = points['LEFT_HIP'].y
                    right_hip_y = points['RIGHT_HIP'].y
                    hip_height  = (left_hip_y + right_hip_y) / 2
                    phase = self.phase_detector.update(hip_height)

                    all_frames.append({
                        'frame':      frame_count,
                        'knee_angle': round(angles.get('avg_knee', 0), 1),
                        'hip_angle':  round(angles.get('avg_hip', 0), 1),
                        'asymmetry':  round(abs(angles.get('left_knee', 0) - angles.get('right_knee', 0)), 1),
                        'phase':      phase,
                    })

                    self._draw_overlay(annotated, angles, phase)

                cv2.imshow('Pose Analysis', annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            frame_count += 1

        cap.release()
        cv2.destroyAllWindows()

        self._print_stats(all_frames)

        if save_json and all_frames:
            with open(save_json, 'w', encoding='utf-8') as f:
                json.dump(all_frames, f, indent=2, ensure_ascii=False)
            print(f"\n💾 Результаты сохранены: {save_json}")

        return all_frames

    # ─── Вспомогательные методы ───────────────────────────────────────────────

    def _calculate_angles(self, points: dict) -> dict:
        angles = {}

        if all(k in points for k in ['LEFT_HIP', 'LEFT_KNEE', 'LEFT_ANKLE']):
            angles['left_knee']  = calculate_angle(points['LEFT_HIP'],  points['LEFT_KNEE'],  points['LEFT_ANKLE'])
            angles['right_knee'] = calculate_angle(points['RIGHT_HIP'], points['RIGHT_KNEE'], points['RIGHT_ANKLE'])
            angles['avg_knee']   = (angles['left_knee'] + angles['right_knee']) / 2

        if all(k in points for k in ['LEFT_KNEE', 'LEFT_HIP', 'LEFT_SHOULDER']):
            angles['left_hip']  = calculate_angle(points['LEFT_KNEE'],  points['LEFT_HIP'],  points['LEFT_SHOULDER'])
            angles['right_hip'] = calculate_angle(points['RIGHT_KNEE'], points['RIGHT_HIP'], points['RIGHT_SHOULDER'])
            angles['avg_hip']   = (angles['left_hip'] + angles['right_hip']) / 2

        return angles

    def _draw_overlay(self, frame, angles: dict, phase: str) -> None:
        color = PHASE_COLORS.get(phase, (255, 255, 255))

        cv2.putText(frame, f"Knee: {angles.get('avg_knee', 0):.0f}°",
                    (50, 50),  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Hip:  {angles.get('avg_hip', 0):.0f}°",
                    (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Phase: {phase}",
                    (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    def _print_stats(self, frames: list) -> None:
        if not frames:
            print("⚠️ Нет данных для статистики")
            return

        knee_vals = [f['knee_angle'] for f in frames if f['knee_angle'] > 0]
        phases    = [f['phase'] for f in frames]

        phase_counts = {}
        for p in phases:
            phase_counts[p] = phase_counts.get(p, 0) + 1

        print(f"\n📊 Статистика по {len(frames)} кадрам:")
        print(f"   Мин. угол колена (глубина):    {min(knee_vals):.1f}°")
        print(f"   Макс. угол колена (выпрямление): {max(knee_vals):.1f}°")
        print(f"   Средний угол колена:            {np.mean(knee_vals):.1f}°")
        print(f"   Средняя асимметрия:             {np.mean([f['asymmetry'] for f in frames]):.1f}°")
        print(f"\n   Распределение по фазам:")
        for phase, count in sorted(phase_counts.items()):
            print(f"     {phase:12s}: {count} кадров")


def parse_args():
    p = argparse.ArgumentParser(description="Анализ техники упражнения по видео")
    p.add_argument("--video",     default="data/videos/squat.mp4",
                   help="Путь к видеофайлу")
    p.add_argument("--save_json", default=None,
                   help="Сохранить результаты в JSON (опционально)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyzer = PoseAnalyzer()
    analyzer.analyze_video(args.video, save_json=args.save_json)