# config.py

MEDIAPIPE_CONFIG = {
    'static_image_mode': False,
    'model_complexity': 1,
    'smooth_landmarks': True,
    'min_detection_confidence': 0.5,
    'min_tracking_confidence': 0.5
}

PHASE_DETECTION = {
    'height_threshold': 0.15  # 15% от общего диапазона высоты таза
}

DEFAULT_BREATHING_PATTERNS = {
    'ECCENTRIC': 'INHALE',
    'BOTTOM': 'HOLD',
    'CONCENTRIC': 'EXHALE',
    'TOP': 'HOLD'
}