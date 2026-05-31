"""
Автоматическое создание шаблонов упражнений из эталонных видео
Поддерживает:
- Эвристический анализ фаз (для мгновенной обратной связи)
- Сохранение временных рядов (для DTW анализа)
"""
import cv2
import numpy as np
import json
from collections import defaultdict
from utils.mediapipe_utils import PoseEstimator
from utils.geometry import calculate_angle, calculate_distance
from config import DEFAULT_BREATHING_PATTERNS, PHASE_DETECTION


class ExerciseTemplateCreator:
    def __init__(self):
        self.pose_estimator = PoseEstimator()

    def create_template_from_video(self, video_path, exercise_name, output_path=None):
        print(f"📝 Создаю шаблон для: {exercise_name}")

        # 1. Извлекаем данные из видео
        frames_data = self._extract_video_data(video_path)

        if not frames_data:
            print("❌ Не удалось извлечь данные из видео")
            return None

        print(f"✅ Извлечено {len(frames_data)} кадров")

        # 2. Анализируем данные и создаём шаблон
        template = self._analyze_frames_data(frames_data, exercise_name)

        # 3. Сохраняем шаблон
        if output_path:
            self._save_template(template, output_path)
        else:
            self._save_template(template, f"data/templates/{exercise_name}_template.json")

        print(f"✅ Шаблон '{exercise_name}' успешно создан!")
        return template

    def _extract_video_data(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames_data = []
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Пропускаем каждый 2-й кадр для оптимизации (15 FPS)
            if frame_count % 2 == 0:
                results, _ = self.pose_estimator.process_frame(frame)

                if results.pose_landmarks:
                    frame_data = self._extract_frame_data(results.pose_landmarks, frame_count)
                    frames_data.append(frame_data)

            frame_count += 1

        cap.release()
        return frames_data

    def _extract_frame_data(self, landmarks, frame_number):
        key_points = self.pose_estimator.extract_key_points(landmarks)

        angles = self._calculate_key_angles(key_points)

        # 🔥 ДОБАВЛЕНО: вычисляем высоту таза (нужно для детекции фаз)
        left_hip_y = key_points['LEFT_HIP'].y
        right_hip_y = key_points['RIGHT_HIP'].y
        hip_height = (left_hip_y + right_hip_y) / 2

        return {
            'frame': frame_number,
            'landmarks': key_points,
            'angles': angles,
            'hip_height': hip_height,  # ← ДОБАВЛЕНО
            'timestamp': frame_number / 15
        }

    def _calculate_key_angles(self, key_points):
        angles = {}

        # Угол в тазобедренном суставе (колено-таз-плечо)
        if all(k in key_points for k in ['LEFT_KNEE', 'LEFT_HIP', 'LEFT_SHOULDER']):
            angles['left_hip'] = calculate_angle(
                key_points['LEFT_KNEE'],
                key_points['LEFT_HIP'],
                key_points['LEFT_SHOULDER']
            )
            # 🔥 ДОБАВЛЕНО: правый тазобедренный (для симметрии)
            angles['right_hip'] = calculate_angle(
                key_points['RIGHT_KNEE'],
                key_points['RIGHT_HIP'],
                key_points['RIGHT_SHOULDER']
            )

        # Угол в коленном суставе
        if all(k in key_points for k in ['LEFT_HIP', 'LEFT_KNEE', 'LEFT_ANKLE']):
            angles['left_knee'] = calculate_angle(
                key_points['LEFT_HIP'],
                key_points['LEFT_KNEE'],
                key_points['LEFT_ANKLE']
            )
            # 🔥 ДОБАВЛЕНО: правый коленный
            angles['right_knee'] = calculate_angle(
                key_points['RIGHT_HIP'],
                key_points['RIGHT_KNEE'],
                key_points['RIGHT_ANKLE']
            )

        # Средние значения (для упрощённой оценки)
        angles['avg_hip'] = (angles.get('left_hip', 0) + angles.get('right_hip', 0)) / 2
        angles['avg_knee'] = (angles.get('left_knee', 0) + angles.get('right_knee', 0)) / 2

        # 🔥 ДОБАВЛЕНО: асимметрия (для выявления перекосов)
        angles['hip_asymmetry'] = abs(angles.get('left_hip', 0) - angles.get('right_hip', 0))
        angles['knee_asymmetry'] = abs(angles.get('left_knee', 0) - angles.get('right_knee', 0))

        return angles

    def _analyze_frames_data(self, frames_data, exercise_name):
        """
        Анализирует все кадры и создаёт шаблон
        Теперь сохраняет сырые последовательности для DTW
        """
        print("🔍 Анализирую фазы упражнения...")

        # Извлекаем ключевые метрики
        hip_angles = [frame['angles']['avg_hip'] for frame in frames_data]
        hip_heights = [frame['hip_height'] for frame in frames_data]

        # Автоматически определяем фазы
        phases = self._auto_detect_phases(hip_angles, hip_heights)

        # Вычисляем темп
        tempo = self._calculate_tempo(frames_data, phases)

        # Определяем дыхание
        breathing = self._define_breathing_pattern(phases)

        # 🔥 НОВОЕ: сохраняем сырые последовательности для DTW
        angle_sequences = {
            'knee_left': [frame['angles']['left_knee'] for frame in frames_data],
            'knee_right': [frame['angles']['right_knee'] for frame in frames_data],
            'knee_avg': [frame['angles']['avg_knee'] for frame in frames_data],
            'hip_left': [frame['angles']['left_hip'] for frame in frames_data],
            'hip_right': [frame['angles']['right_hip'] for frame in frames_data],
            'hip_avg': [frame['angles']['avg_hip'] for frame in frames_data],
            'hip_height': [frame['hip_height'] for frame in frames_data],
            'asymmetry_hip': [frame['angles']['hip_asymmetry'] for frame in frames_data],
            'asymmetry_knee': [frame['angles']['knee_asymmetry'] for frame in frames_data]
        }

        # Создаём шаблон
        template = {
            'name': exercise_name,
            'total_frames': len(frames_data),
            'total_duration': len(frames_data) / 15,
            'fps': 15,
            'phases': phases,
            'phase_statistics': self._calculate_phase_statistics(frames_data, phases),
            'tempo': tempo,
            'breathing': breathing,
            'reference_ranges': self._calculate_reference_ranges(frames_data, phases),
            # 🔥 НОВЫЕ ПОЛЯ для DTW
            'angle_sequences': angle_sequences,
            'metadata': {
                'exercise_type': exercise_name,
                'analysis_method': 'hybrid_phase_dtw',
                'total_frames_analyzed': len(frames_data)
            }
        }

        return template

    def _auto_detect_phases(self, hip_angles, hip_heights):
        """
        Автоматически определяет фазы упражнения на основе высоты таза
        """
        phases = ['START']

        if not hip_heights:
            return phases

        min_height = min(hip_heights)
        max_height = max(hip_heights)
        height_range = max_height - min_height
        threshold = height_range * PHASE_DETECTION['height_threshold']

        for i in range(1, len(hip_heights)):
            current_height = hip_heights[i]
            prev_height = hip_heights[i - 1]

            if current_height <= min_height + threshold:
                phases.append('BOTTOM')
            elif current_height >= max_height - threshold:
                phases.append('TOP')
            elif current_height > prev_height:
                phases.append('CONCENTRIC')
            elif current_height < prev_height:
                phases.append('ECCENTRIC')
            else:
                phases.append('HOLD')

        return phases

    def _calculate_tempo(self, frames_data, phases):
        """Вычисляет темп выполнения упражнения"""
        phase_durations = defaultdict(float)

        for phase in set(phases):
            phase_frames = [i for i, p in enumerate(phases) if p == phase]
            if phase_frames:
                duration = len(phase_frames) / 15
                phase_durations[phase] = round(duration, 1)

        eccentric = phase_durations.get('ECCENTRIC', 0)
        hold = phase_durations.get('BOTTOM', phase_durations.get('HOLD', 0))
        concentric = phase_durations.get('CONCENTRIC', 0)

        tempo_pattern = f"{int(eccentric)}-{int(hold)}-{int(concentric)}"

        return {
            'phase_durations': dict(phase_durations),
            'tempo_pattern': tempo_pattern
        }

    def _define_breathing_pattern(self, phases):
        """Определяет паттерн дыхания на основе фаз"""
        breathing = {}
        unique_phases = set(phases)

        for phase in unique_phases:
            breathing[phase] = DEFAULT_BREATHING_PATTERNS.get(phase, 'NORMAL')

        return breathing

    def _calculate_phase_statistics(self, frames_data, phases):
        """Вычисляет статистику по фазам"""
        phase_stats = defaultdict(list)

        for frame_data, phase in zip(frames_data, phases):
            phase_stats[phase].append(frame_data['angles'])

        result = {}
        for phase, angles_list in phase_stats.items():
            if angles_list:
                hip_angles = [a['avg_hip'] for a in angles_list]
                knee_angles = [a['avg_knee'] for a in angles_list]

                result[phase] = {
                    'avg_hip_angle': round(np.mean(hip_angles), 1),
                    'std_hip_angle': round(np.std(hip_angles), 1),
                    'avg_knee_angle': round(np.mean(knee_angles), 1),
                    'std_knee_angle': round(np.std(knee_angles), 1),
                    'sample_count': len(angles_list)
                }

        return result

    def _calculate_reference_ranges(self, frames_data, phases):
        """Вычисляет эталонные диапазоны углов для каждой фазы"""
        ranges = {}

        for phase in set(phases):
            phase_frames = [fd for fd, p in zip(frames_data, phases) if p == phase]
            if phase_frames:
                hip_angles = [f['angles']['avg_hip'] for f in phase_frames]
                knee_angles = [f['angles']['avg_knee'] for f in phase_frames]

                ranges[phase] = {
                    'hip_angle_range': (round(np.min(hip_angles), 1), round(np.max(hip_angles), 1)),
                    'knee_angle_range': (round(np.min(knee_angles), 1), round(np.max(knee_angles), 1))
                }

        return ranges

    def _save_template(self, template, file_path):
        """Сохраняет шаблон в JSON файл"""
        import os
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(template, f, indent=2, ensure_ascii=False)

        print(f"💾 Шаблон сохранён: {file_path}")


# Пример использования
if __name__ == "__main__":
    creator = ExerciseTemplateCreator()

    template = creator.create_template_from_video(
        video_path="data/videos/squat.mp4",  # замените на ваше видео
        exercise_name="squat"
    )

    if template:
        print("📊 Статистика шаблона:")
        print(f"   Фазы: {list(template['phase_statistics'].keys())}")
        print(f"   Темп: {template['tempo']['tempo_pattern']}")
        print(f"   Всего кадров: {template['total_frames']}")
        print(f"   Доступно последовательностей для DTW: {list(template['angle_sequences'].keys())}")