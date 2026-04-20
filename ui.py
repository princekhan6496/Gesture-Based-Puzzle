import cv2
import numpy as np


def draw_roi_box(frame, pt1, pt2, color=(0, 255, 0), thickness=2):
    cv2.rectangle(frame, pt1, pt2, color, thickness)
    cv2.circle(frame, pt1, 6, (255, 255, 0), -1)
    cv2.circle(frame, pt2, 6, (255, 255, 0), -1)


def draw_hand_landmarks(frame, hand_landmarks, w, h, color=(0, 200, 255)):
    connections = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (5,9),(9,10),(10,11),(11,12),
        (9,13),(13,14),(14,15),(15,16),
        (13,17),(17,18),(18,19),(19,20),
        (0,17)
    ]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]
    for a, b in connections:
        cv2.line(frame, pts[a], pts[b], (100, 100, 100), 1)
    for pt in pts:
        cv2.circle(frame, pt, 3, color, -1)


def draw_text(frame, text, pos, scale=0.6, color=(255, 255, 255), thickness=1, bg=True):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if bg:
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        x, y = pos
        cv2.rectangle(frame, (x - 2, y - th - 4), (x + tw + 2, y + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, pos, font, scale, color, thickness, cv2.LINE_AA)


def draw_status_bar(frame, state, grid_size, solved=False):
    h, w = frame.shape[:2]
    bar = np.zeros((40, w, 3), dtype=np.uint8)
    bar[:] = (30, 30, 30)

    status_map = {
        "idle":    "Open both hands to select ROI",
        "roi":     "Move hands to resize ROI | Pinch to capture",
        "puzzle":  "Pinch + Drag tiles | Press R to reshuffle | Q to quit",
        "solved":  "PUZZLE SOLVED! Press R to play again | Q to quit",
    }
    msg = status_map.get(state, "")
    if solved:
        msg = status_map["solved"]
    color = (0, 255, 100) if solved else (200, 200, 200)
    cv2.putText(bar, msg, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    cv2.putText(bar, f"Grid: {grid_size}x{grid_size}", (w - 120, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 200, 255), 1, cv2.LINE_AA)
    frame[h - 40:h] = bar


def draw_pinch_indicator(frame, point, active=True):
    color = (0, 255, 0) if active else (100, 100, 100)
    cv2.circle(frame, point, 14, color, 2)
    cv2.circle(frame, point, 4, color, -1)


def draw_puzzle_frame_border(frame, ox, oy, pw, ph, solved=False):
    color = (0, 255, 100) if solved else (255, 200, 50)
    cv2.rectangle(frame, (ox - 2, oy - 2), (ox + pw + 2, oy + ph + 2), color, 3)


def blend_overlay(base, overlay, alpha=0.6):
    return cv2.addWeighted(base, 1 - alpha, overlay, alpha, 0)
