# Exercise Analyzer

Анализ техники выполнения упражнений по видео с помощью MediaPipe и DTW.

Система извлекает ключевые точки тела, вычисляет углы суставов, определяет фазы движения и сравнивает технику пользователя с эталонным шаблоном через Dynamic Time Warping.

---

## Как это работает

**1. Извлечение позы** — MediaPipe определяет координаты ключевых точек тела на каждом кадре.

**2. Вычисление углов** — по тройкам точек (бедро–колено–голеностоп и т.д.) рассчитываются углы суставов.

**3. Детекция фаз** — движение разбивается на фазы по динамике высоты таза: TOP → ECCENTRIC → BOTTOM → CONCENTRIC → TOP.

**4. DTW-оценка** — траектория углов пользователя сравнивается с эталонной последовательностью из шаблона. DTW позволяет корректно сравнивать движения, выполненные в разном темпе.

---

## Структура проекта

```
exercise-analyzer/
├── main.py                  — анализ видео в реальном времени
├── phase_detector.py        — детектор фаз движения
├── template_creator.py      — создание эталонных шаблонов из видео
├── dtw_evaluator.py         — оценка техники через DTW
├── config.py                — настройки MediaPipe и детектора фаз
├── utils/
│   ├── mediapipe_utils.py   — обёртка над MediaPipe Pose
│   └── geometry.py          — вычисление углов и расстояний
├── tests/
│   ├── test_basic.py        — базовая проверка извлечения углов
│   └── test_phases.py       — визуализация детекции фаз
└── data/
    ├── videos/              — входные видеофайлы (не включены в репозиторий)
    └── templates/           — JSON-шаблоны упражнений
```

---

## Установка

```bash
pip install -r requirements.txt
```

> `dtaidistance` — опциональная зависимость. Без неё DTW-оценка автоматически переключается на RMSE.

---

## Запуск

### Анализ видео

```bash
python main.py --video data/videos/squat.mp4
```

С сохранением результатов в JSON:

```bash
python main.py --video data/videos/squat.mp4 --save_json results.json
```

### Создание эталонного шаблона

```bash
python template_creator.py
```

Шаблон сохраняется в `data/templates/<exercise>_template.json` и содержит эталонные последовательности углов, диапазоны по фазам и паттерн дыхания.

### DTW-оценка техники

```python
from dtw_evaluator import DTWEvaluator

evaluator = DTWEvaluator("data/templates/squat_template.json")

# Добавляем кадры в процессе выполнения
evaluator.add_frame({'avg_knee': 95, 'avg_hip': 120})

# Получаем оценку
result = evaluator.evaluate_current()
print(result['quality_score'])   # 0–100
print(result['feedback'])
```

### Тесты

```bash
# Базовая проверка углов
python tests/test_basic.py

# Визуализация детекции фаз + график высоты таза
python tests/test_phases.py
```

---

## Отслеживаемые метрики

| Метрика | Описание |
|---|---|
| Угол колена | Глубина приседа, диапазон движения |
| Угол таза | Наклон корпуса, положение спины |
| Асимметрия | Разница углов левой и правой стороны |
| Фаза | TOP / ECCENTRIC / BOTTOM / CONCENTRIC / HOLD |
| DTW-оценка | Сходство траектории с эталоном (0–100) |

---

## Зависимости

| Пакет | Назначение |
|---|---|
| mediapipe | детекция ключевых точек тела |
| opencv-python | захват и отображение видео |
| numpy | работа с массивами и интерполяция |
| matplotlib | графики (test_phases.py) |
| dtaidistance | DTW-расстояние между временными рядами |