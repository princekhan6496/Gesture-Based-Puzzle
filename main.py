import cv2
import numpy as np
import mediapipe as mp
import random

from gesture import (
    is_open_hand, is_pinching, get_pinch_point,
    get_hand_center, smooth_point, distance
)
from puzzle import Puzzle
from ui import (
    draw_roi_box, draw_hand_landmarks, draw_status_bar,
    draw_pinch_indicator, draw_puzzle_frame_border, draw_text
)

GRID_SIZE = 3
PUZZLE_DISPLAY_SIZE = 420
MIN_ROI = 80
PINCH_DRAG_THRESHOLD = 35
CAPTURE_HOLD_FRAMES = 8


def get_sorted_roi(p1, p2):
    x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
    x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])
    return (x1, y1), (x2, y2)


def crop_and_resize(frame, roi_pt1, roi_pt2, size):
    x1, y1 = roi_pt1
    x2, y2 = roi_pt2
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size))


def run():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
        model_complexity=0
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    state = "idle"
    roi_pt1, roi_pt2 = None, None
    smooth_pt1, smooth_pt2 = None, None
    puzzle = None
    puzzle_origin = (50, 50)

    dragging_grid_pos = None
    drag_tile_img = None
    drag_px = None
    smooth_drag = None
    pinch_was_active = [False, False]
    capture_hold = 0
    solved = False

    grid_size = GRID_SIZE

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        detected_hands = results.multi_hand_landmarks or []
        display = frame.copy()

        for hl in detected_hands:
            draw_hand_landmarks(display, hl, w, h)

        if state == "idle" or state == "roi":
            if len(detected_hands) == 2:
                h1, h2 = detected_hands[0], detected_hands[1]
                c1 = get_hand_center(h1, w, h)
                c2 = get_hand_center(h2, w, h)

                smooth_pt1 = smooth_point(smooth_pt1, c1)
                smooth_pt2 = smooth_point(smooth_pt2, c2)

                both_open = is_open_hand(h1, w, h) and is_open_hand(h2, w, h)
                p1_pinch = is_pinching(h1, w, h)
                p2_pinch = is_pinching(h2, w, h)

                if both_open or state == "roi":
                    state = "roi"
                    pt1, pt2 = get_sorted_roi(smooth_pt1, smooth_pt2)
                    roi_pt1, roi_pt2 = pt1, pt2

                    rw = roi_pt2[0] - roi_pt1[0]
                    rh = roi_pt2[1] - roi_pt1[1]
                    if rw > MIN_ROI and rh > MIN_ROI:
                        draw_roi_box(display, roi_pt1, roi_pt2)
                        draw_text(display, "Pinch to capture", (roi_pt1[0], roi_pt1[1] - 10),
                                  color=(0, 255, 200))

                    if (p1_pinch or p2_pinch) and rw > MIN_ROI and rh > MIN_ROI:
                        capture_hold += 1
                        prog = int((capture_hold / CAPTURE_HOLD_FRAMES) * rw)
                        cv2.rectangle(display, roi_pt1,
                                      (roi_pt1[0] + prog, roi_pt1[1] + 6), (0, 255, 0), -1)
                        if capture_hold >= CAPTURE_HOLD_FRAMES:
                            crop = crop_and_resize(frame, roi_pt1, roi_pt2, PUZZLE_DISPLAY_SIZE)
                            if crop is not None:
                                puzzle = Puzzle(crop, grid_size)
                                pox = (w - PUZZLE_DISPLAY_SIZE) // 2
                                poy = (h - 40 - PUZZLE_DISPLAY_SIZE) // 2
                                puzzle_origin = (pox, poy)
                                state = "puzzle"
                                solved = False
                                capture_hold = 0
                    else:
                        capture_hold = max(0, capture_hold - 1)
            else:
                smooth_pt1 = None
                smooth_pt2 = None
                capture_hold = 0
                if state == "roi":
                    state = "idle"

        elif state == "puzzle" and puzzle is not None:
            ox, oy = puzzle_origin
            pw = ph = PUZZLE_DISPLAY_SIZE

            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            canvas[:] = (20, 20, 20)
            canvas[oy:oy + ph, ox:ox + pw] = np.zeros((ph, pw, 3), dtype=np.uint8)

            puzzle.render(canvas, ox, oy,
                          dragging_pos=dragging_grid_pos,
                          drag_tile_img=drag_tile_img,
                          drag_px=smooth_drag)

            draw_puzzle_frame_border(canvas, ox, oy, pw, ph, solved=solved)

            alpha = 0.15
            display = cv2.addWeighted(display, alpha, canvas, 1 - alpha, 0)
            puzzle.render(display, ox, oy,
                          dragging_pos=dragging_grid_pos,
                          drag_tile_img=drag_tile_img,
                          drag_px=smooth_drag)
            draw_puzzle_frame_border(display, ox, oy, pw, ph, solved=solved)

            if len(detected_hands) >= 1:
                active_hand = detected_hands[0]
                pinching = is_pinching(active_hand, w, h, threshold=PINCH_DRAG_THRESHOLD)
                pinch_pt = get_pinch_point(active_hand, w, h)
                smooth_drag = smooth_point(smooth_drag, pinch_pt, alpha=0.5)

                draw_pinch_indicator(display, pinch_pt if smooth_drag is None else smooth_drag,
                                     active=pinching)

                if pinching and not pinch_was_active[0]:
                    gpos = puzzle.grid_pos_from_px(pinch_pt[0], pinch_pt[1], ox, oy)
                    if gpos is not None:
                        dragging_grid_pos = gpos
                        drag_tile_img = puzzle.tiles[puzzle.grid[gpos]].copy()

                elif pinching and dragging_grid_pos is not None:
                    pass

                elif not pinching and dragging_grid_pos is not None:
                    drop_pos = puzzle.grid_pos_from_px(pinch_pt[0], pinch_pt[1], ox, oy)
                    if drop_pos is not None and drop_pos != dragging_grid_pos:
                        puzzle.swap_tiles(dragging_grid_pos, drop_pos)
                        if puzzle.is_solved():
                            solved = True
                            state = "puzzle"
                    dragging_grid_pos = None
                    drag_tile_img = None

                pinch_was_active[0] = pinching
            else:
                if dragging_grid_pos is not None:
                    dragging_grid_pos = None
                    drag_tile_img = None
                pinch_was_active[0] = False
                smooth_drag = None

        draw_status_bar(display, state, grid_size, solved=solved)

        if state == "idle":
            draw_text(display, "Open BOTH hands to start ROI selection",
                      (w // 2 - 220, h // 2), scale=0.7, color=(0, 220, 255))

        cv2.imshow("Hand Gesture Puzzle", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            if puzzle:
                puzzle.shuffle()
                solved = False
            else:
                state = "idle"
                roi_pt1 = roi_pt2 = None
                smooth_pt1 = smooth_pt2 = None
        elif key == ord('2'):
            grid_size = 2
        elif key == ord('3'):
            grid_size = 3
        elif key == ord('4'):
            grid_size = 4

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    run()
