import math
import numpy as np


SMOOTHING = 0.5


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def landmark_to_px(landmark, w, h):
    return int(landmark.x * w), int(landmark.y * h)


def get_fingertips(hand_landmarks, w, h):
    tips = [4, 8, 12, 16, 20]
    return [landmark_to_px(hand_landmarks.landmark[i], w, h) for i in tips]


def is_finger_up(hand_landmarks, tip_id, pip_id, w, h):
    tip = landmark_to_px(hand_landmarks.landmark[tip_id], w, h)
    pip = landmark_to_px(hand_landmarks.landmark[pip_id], w, h)
    return tip[1] < pip[1]


def is_open_hand(hand_landmarks, w, h):
    finger_pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
    up_count = sum(
        1 for tip, pip in finger_pairs
        if is_finger_up(hand_landmarks, tip, pip, w, h)
    )
    thumb_tip = landmark_to_px(hand_landmarks.landmark[4], w, h)
    thumb_mcp = landmark_to_px(hand_landmarks.landmark[2], w, h)
    thumb_up = thumb_tip[0] < thumb_mcp[0] or thumb_tip[1] < thumb_mcp[1]
    return up_count >= 3


def get_pinch_point(hand_landmarks, w, h):
    thumb = landmark_to_px(hand_landmarks.landmark[4], w, h)
    index = landmark_to_px(hand_landmarks.landmark[8], w, h)
    return ((thumb[0] + index[0]) // 2, (thumb[1] + index[1]) // 2)


def is_pinching(hand_landmarks, w, h, threshold=40):
    thumb = landmark_to_px(hand_landmarks.landmark[4], w, h)
    index = landmark_to_px(hand_landmarks.landmark[8], w, h)
    return distance(thumb, index) < threshold


def smooth_point(prev, curr, alpha=SMOOTHING):
    if prev is None:
        return curr
    return (
        int(prev[0] * (1 - alpha) + curr[0] * alpha),
        int(prev[1] * (1 - alpha) + curr[1] * alpha),
    )


def get_wrist(hand_landmarks, w, h):
    return landmark_to_px(hand_landmarks.landmark[0], w, h)


def get_hand_center(hand_landmarks, w, h):
    xs = [hand_landmarks.landmark[i].x * w for i in range(21)]
    ys = [hand_landmarks.landmark[i].y * h for i in range(21)]
    return int(sum(xs) / 21), int(sum(ys) / 21)
