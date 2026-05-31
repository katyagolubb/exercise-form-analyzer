"""
phase_detector.py — Детектор фаз упражнений

Определяет текущую фазу движения на основе положения ключевых точек тела:
  - TOP        — верхняя точка (выпрямленное положение)
  - ECCENTRIC  — опускание (уступающая фаза)
  - BOTTOM     — нижняя точка (максимальное сгибание)
  - CONCENTRIC — подъём (преодолевающая фаза)
  - HOLD       — статическое удержание

Статус: в разработке
"""

from typing import Dict, Optional


class PhaseDetector:
    """
    Определяет фазу упражнения по высоте таза и динамике движения.

    Фазы определяются на основе нормализованной высоты таза относительно
    минимума и максимума, зафиксированных за время выполнения упражнения.
    """

    # Пороги для определения фаз (доля от общего диапазона высоты)
    BOTTOM_THRESHOLD = 0.15   # нижние 15% диапазона → фаза BOTTOM
    TOP_THRESHOLD    = 0.85   # верхние 15% диапазона → фаза TOP

    def __init__(self):
        self.min_height: Optional[float] = None
        self.max_height: Optional[float] = None
        self.prev_height: Optional[float] = None
        self.current_phase: str = 'TOP'
        self._history: list = []

    def update(self, hip_height: float) -> str:
        """
        Обновляет состояние детектора и возвращает текущую фазу.

        Args:
            hip_height: нормализованная Y-координата таза (0 = верх кадра, 1 = низ)

        Returns:
            строка с названием фазы: 'TOP', 'BOTTOM', 'ECCENTRIC', 'CONCENTRIC', 'HOLD'
        """
        self._history.append(hip_height)

        # Обновляем границы диапазона
        if self.min_height is None or hip_height < self.min_height:
            self.min_height = hip_height
        if self.max_height is None or hip_height > self.max_height:
            self.max_height = hip_height

        height_range = (self.max_height - self.min_height) if self.max_height != self.min_height else 1e-6
        normalized = (hip_height - self.min_height) / height_range

        # Определяем фазу
        if normalized <= self.BOTTOM_THRESHOLD:
            phase = 'BOTTOM'
        elif normalized >= self.TOP_THRESHOLD:
            phase = 'TOP'
        elif self.prev_height is not None:
            delta = hip_height - self.prev_height
            if abs(delta) < 1e-4:
                phase = 'HOLD'
            elif delta > 0:
                # Таз опускается (Y растёт в координатах изображения)
                phase = 'ECCENTRIC'
            else:
                phase = 'CONCENTRIC'
        else:
            phase = 'HOLD'

        self.prev_height = hip_height
        self.current_phase = phase
        return phase

    def reset(self) -> None:
        """Сбрасывает состояние детектора для нового подхода."""
        self.min_height  = None
        self.max_height  = None
        self.prev_height = None
        self.current_phase = 'TOP'
        self._history.clear()

    def get_phase(self) -> str:
        """Возвращает последнюю определённую фазу."""
        return self.current_phase

    def get_history(self) -> list:
        """Возвращает историю высот таза."""
        return list(self._history)


# Быстрая проверка
if __name__ == "__main__":
    detector = PhaseDetector()

    # Симуляция одного подхода приседания
    # (Y растёт вниз: 0.4 = стоит, 0.7 = присел)
    test_heights = [
        0.40, 0.42, 0.45, 0.50, 0.55,  # опускание
        0.60, 0.65, 0.68, 0.70,         # достигаем дна
        0.70, 0.68, 0.65,               # начало подъёма
        0.55, 0.48, 0.43, 0.40,         # подъём
    ]

    print("Симуляция детекции фаз:")
    for i, h in enumerate(test_heights):
        phase = detector.update(h)
        print(f"  Кадр {i+1:2d} | высота таза: {h:.2f} | фаза: {phase}")