"""
DTW (Dynamic Time Warping) оценщик качества выполнения упражнений

Что это такое:
DTW - алгоритм, который сравнивает две временные последовательности,
даже если они идут с разной скоростью. Это идеально для сравнения
движений пользователя с эталоном, т.к. люди делают упражнения в разном темпе.

Как работает:
1. Берём эталонную последовательность углов (из шаблона)
2. Берём последовательность пользователя (в реальном времени)
3. DTW находит оптимальное "растяжение" времени для совмещения
4. Расстояние DTW = насколько сильно отличаются траектории

Чем меньше расстояние → тем лучше техника
"""
import json
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque

try:
    from dtaidistance import dtw
except ImportError:
    print("⚠️ Библиотека dtaidistance не установлена. Установите: pip install dtaidistance")
    dtw = None


class DTWEvaluator:
    """
    Оценщик качества упражнений на основе DTW

    Использует полные временные ряды углов, а не только ключевые точки,
    что позволяет оценивать плавность движения и темп.
    """

    def __init__(self, template_path: str, use_side: str = 'avg'):
        """
        Args:
            template_path: путь к JSON-шаблону (созданному template_creator)
            use_side: какую сторону использовать ('avg', 'left', 'right')
        """
        with open(template_path, 'r', encoding='utf-8') as f:
            self.template = json.load(f)

        self.use_side = use_side
        self.fps = self.template.get('fps', 15)

        # Извлекаем эталонные последовательности
        self.reference_sequences = self.template['angle_sequences']

        # Выбираем основную последовательность для сравнения
        self.reference = self._get_sequence('knee')

        # Дополнительные последовательности для детального анализа
        self.reference_hip = self._get_sequence('hip')
        self.reference_height = self.reference_sequences['hip_height']

        # Параметры для накопления пользовательских данных
        self.user_buffer = deque(maxlen=len(self.reference) * 2)

        # Пороги для оценки
        self.thresholds = {
            'excellent': 0.15,  # <15% от макс. расстояния → отлично
            'good': 0.30,  # <30% → хорошо
            'acceptable': 0.50,  # <50% → приемлемо
            'poor': 0.70  # >70% → плохо
        }

        # Максимальное возможное DTW расстояние (для нормировки)
        self.max_possible_distance = 180 * len(self.reference)  # макс. угол 180° * длина

    def _get_sequence(self, joint: str) -> List[float]:
        """Получает последовательность для указанного сустава"""
        key = f"{joint}_{self.use_side}"
        if key in self.reference_sequences:
            return self.reference_sequences[key]
        return self.reference_sequences.get(f"{joint}_avg", [])

    def add_frame(self, angles: Dict[str, float]) -> None:
        """
        Добавляет один кадр пользователя в буфер

        Args:
            angles: словарь с углами (avg_knee, avg_hip и т.д.)
        """
        # Берём угол колена (основной показатель)
        knee_angle = angles.get('avg_knee', angles.get('left_knee', 0))
        self.user_buffer.append(knee_angle)

    def evaluate_current(self) -> Dict:
        """
        Оценивает текущую накопленную последовательность пользователя

        Returns:
            словарь с результатами оценки
        """
        user_sequence = list(self.user_buffer)

        if len(user_sequence) < len(self.reference) * 0.5:
            return {
                'status': 'insufficient_data',
                'message': f'Недостаточно данных ({len(user_sequence)}/{len(self.reference)} кадров)',
                'score': None
            }

        # Выравниваем длины последовательностей
        aligned_user = self._align_sequences(user_sequence, self.reference)

        # Вычисляем DTW расстояние
        if dtw is None:
            return self._fallback_evaluation(aligned_user)

        distance = dtw.distance(self.reference, aligned_user)

        # Нормируем в процент качества (0 = идеально, 100 = очень плохо)
        normalized_distance = distance / self.max_possible_distance
        quality_percent = max(0, 100 - (normalized_distance * 100))

        # Определяем уровень
        if normalized_distance < self.thresholds['excellent']:
            level = 'excellent'
            feedback = 'Отличная техника! Движение очень близко к эталону.'
        elif normalized_distance < self.thresholds['good']:
            level = 'good'
            feedback = 'Хорошая техника. Небольшие отклонения от эталона.'
        elif normalized_distance < self.thresholds['acceptable']:
            level = 'acceptable'
            feedback = 'Приемлемая техника. Работайте над плавностью движения.'
        elif normalized_distance < self.thresholds['poor']:
            level = 'poor'
            feedback = 'Техника требует улучшения. Обратите внимание на траекторию движения.'
        else:
            level = 'very_poor'
            feedback = 'Техника сильно отличается от эталона. Рекомендуется повторить упражнение медленнее.'

        return {
            'status': 'success',
            'dtw_distance': round(distance, 2),
            'quality_score': round(quality_percent, 1),
            'level': level,
            'feedback': feedback,
            'normalized_distance': round(normalized_distance, 3),
            'frames_analyzed': len(aligned_user),
            'reference_frames': len(self.reference)
        }

    def _align_sequences(self, user_seq: List[float], ref_seq: List[float]) -> List[float]:
        """
        Выравнивает длину пользовательской последовательности под эталон

        - Если пользовательская короче → интерполяция
        - Если длиннее → обрезаем
        """
        if len(user_seq) == len(ref_seq):
            return user_seq

        if len(user_seq) > len(ref_seq):
            # Обрезаем до длины эталона
            return user_seq[:len(ref_seq)]

        # Интерполяция для короткой последовательности
        x_old = np.linspace(0, 1, len(user_seq))
        x_new = np.linspace(0, 1, len(ref_seq))

        interpolated = np.interp(x_new, x_old, user_seq)
        return interpolated.tolist()

    def _fallback_evaluation(self, user_seq: List[float]) -> Dict:
        """
        Упрощённая оценка без DTW (если библиотека не установлена)
        Использует среднеквадратичную ошибку (RMSE)
        """
        mse = np.mean((np.array(self.reference) - np.array(user_seq)) ** 2)
        rmse = np.sqrt(mse)

        # Нормируем RMSE (максимум ~180 градусов)
        normalized_rmse = rmse / 180
        quality = max(0, 100 - normalized_rmse * 100)

        return {
            'status': 'success_fallback',
            'method': 'RMSE (DTW unavailable)',
            'rmse': round(rmse, 2),
            'quality_score': round(quality, 1),
            'level': 'good' if quality > 70 else 'needs_improvement',
            'feedback': f'Среднее отклонение: {round(rmse, 1)}° от эталона.'
        }

    def reset(self) -> None:
        """Очищает буфер пользователя (для нового подхода)"""
        self.user_buffer.clear()

    def get_reference_length(self) -> int:
        """Возвращает длину эталонной последовательности"""
        return len(self.reference)

    def get_progress_percent(self) -> float:
        """Возвращает прогресс накопления данных (0-100%)"""
        return min(100, len(self.user_buffer) / len(self.reference) * 100)


class HybridEvaluator:
    """
    Гибридный оценщик: комбинирует DTW и фазовый анализ

    DTW даёт общую оценку качества всей траектории.
    Фазовый анализ даёт конкретные ошибки по фазам (BOTTOM, TOP и т.д.)
    """

    def __init__(self, template_path: str):
        self.dtw_evaluator = DTWEvaluator(template_path)
        self.template = self.dtw_evaluator.template
        self.reference_ranges = self.template.get('reference_ranges', {})

    def add_frame(self, angles: Dict[str, float], phase: str) -> None:
        """
        Добавляет кадр с углами и фазой

        Args:
            angles: словарь с углами
            phase: текущая фаза (BOTTOM, TOP, CONCENTRIC, ECCENTRIC)
        """
        self.dtw_evaluator.add_frame(angles)
        self.current_phase = phase

    def evaluate_phase(self, angles: Dict[str, float], phase: str) -> List[str]:
        """
        Оценивает текущую фазу на основе эталонных диапазонов

        Returns:
            список ошибок для этой фазы
        """
        errors = []

        if phase not in self.reference_ranges:
            return errors

        ranges = self.reference_ranges[phase]

        # Проверяем угол колена
        if 'knee_angle_range' in ranges:
            knee_angle = angles.get('avg_knee', angles.get('left_knee', 0))
            min_angle, max_angle = ranges['knee_angle_range']

            if knee_angle < min_angle:
                errors.append(f"⚠️ Колено согнуто слишком сильно ({knee_angle}°, эталон: {min_angle}-{max_angle}°)")
            elif knee_angle > max_angle:
                if phase == 'BOTTOM':
                    errors.append(f"⚠️ Недостаточная глубина приседа ({knee_angle}°, должно быть <{max_angle}°)")
                else:
                    errors.append(f"⚠️ Угол колена выходит за пределы нормы ({knee_angle}°)")

        # Проверяем угол таза (спина)
        if 'hip_angle_range' in ranges:
            hip_angle = angles.get('avg_hip', angles.get('left_hip', 0))
            min_angle, max_angle = ranges['hip_angle_range']

            if hip_angle < min_angle:
                errors.append(f"⚠️ Слишком сильный наклон корпуса вперёд")
            elif hip_angle > max_angle:
                errors.append(f"⚠️ Спина слишком вертикальна для этой фазы")

        # Проверяем симметрию
        asymmetry = angles.get('knee_asymmetry', 0)
        if asymmetry > 15:
            errors.append(f"⚠️ Перекос в коленях ({asymmetry:.0f}° разницы между ногами)")

        return errors

    def get_full_evaluation(self) -> Dict:
        """
        Полная оценка: DTW + последняя фазовая оценка
        """
        dtw_result = self.dtw_evaluator.evaluate_current()

        return {
            'dtw_assessment': dtw_result,
            'hybrid_note': 'DTW оценивает траекторию целиком, фазовый анализ — конкретные положения'
        }

    def reset(self) -> None:
        """Сброс для нового подхода"""
        self.dtw_evaluator.reset()


# Пример использования
if __name__ == "__main__":
    # 1. Сначала создаём шаблон (запустите template_creator)
    # 2. Затем используем оценщик

    try:
        evaluator = DTWEvaluator("data/templates/squat_template.json")
        print(f"✅ Загружен шаблон: {evaluator.template['name']}")
        print(f"   Длина эталонной последовательности: {evaluator.get_reference_length()} кадров")

        # Симуляция добавления кадров пользователя
        test_angles = {'avg_knee': 95, 'avg_hip': 120}
        evaluator.add_frame(test_angles)

        print(f"   Прогресс: {evaluator.get_progress_percent():.0f}%")

    except FileNotFoundError:
        print("❌ Шаблон не найден. Сначала создайте его с помощью template_creator.py")