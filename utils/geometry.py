"""
Математические функции для работы с позами
"""
import numpy as np
import math


def calculate_angle(a, b, c):
    if hasattr(a, 'x'):
        a = (a.x, a.y)
        b = (b.x, b.y)
        c = (c.x, c.y)

    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])

    dot_product = ba[0] * bc[0] + ba[1] * bc[1]

    magnitude_ba = math.sqrt(ba[0] ** 2 + ba[1] ** 2)
    magnitude_bc = math.sqrt(bc[0] ** 2 + bc[1] ** 2)

    if magnitude_ba == 0 or magnitude_bc == 0:
        return 0

    cosine_angle = dot_product / (magnitude_ba * magnitude_bc)
    cosine_angle = max(-1.0, min(1.0, cosine_angle))

    angle = math.degrees(math.acos(cosine_angle))

    return angle


def calculate_distance(point1, point2):
    if hasattr(point1, 'x'):
        point1 = (point1.x, point1.y)
        point2 = (point2.x, point2.y)

    return math.sqrt((point2[0] - point1[0]) ** 2 + (point2[1] - point1[1]) ** 2)


def normalize_landmarks(landmarks, image_shape):
    height, width = image_shape[:2]

    normalized = []
    for landmark in landmarks:
        normalized.append({
            'x': landmark.x * width,
            'y': landmark.y * height,
            'z': landmark.z,
            'visibility': landmark.visibility
        })

    return normalized