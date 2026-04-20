import numpy as np
import random


class Puzzle:
    def __init__(self, image, grid_size=3):
        self.grid_size = grid_size
        self.source_image = image.copy()
        self.tiles = []
        self.grid = []
        self.tile_w = 0
        self.tile_h = 0
        self._build(image)

    def _build(self, image):
        n = self.grid_size
        h, w = image.shape[:2]
        self.tile_h = h // n
        self.tile_w = w // n
        self.tiles = []
        for row in range(n):
            for col in range(n):
                y1 = row * self.tile_h
                y2 = y1 + self.tile_h
                x1 = col * self.tile_w
                x2 = x1 + self.tile_w
                tile = image[y1:y2, x1:x2].copy()
                self.tiles.append(tile)
        self.grid = list(range(n * n))
        self.shuffle()

    def shuffle(self):
        random.shuffle(self.grid)

    def get_tile_at(self, grid_pos):
        return self.grid[grid_pos]

    def swap_tiles(self, pos1, pos2):
        self.grid[pos1], self.grid[pos2] = self.grid[pos2], self.grid[pos1]

    def grid_pos_from_px(self, px, py, origin_x, origin_y):
        col = (px - origin_x) // self.tile_w
        row = (py - origin_y) // self.tile_h
        n = self.grid_size
        if 0 <= col < n and 0 <= row < n:
            return int(row * n + col)
        return None

    def tile_origin(self, grid_pos, origin_x, origin_y):
        n = self.grid_size
        row = grid_pos // n
        col = grid_pos % n
        return origin_x + col * self.tile_w, origin_y + row * self.tile_h

    def is_solved(self):
        return self.grid == list(range(self.grid_size * self.grid_size))

    def render(self, canvas, origin_x, origin_y, dragging_pos=None, drag_tile_img=None, drag_px=None):
        n = self.grid_size
        for gpos in range(n * n):
            if gpos == dragging_pos:
                continue
            tile_idx = self.grid[gpos]
            ox, oy = self.tile_origin(gpos, origin_x, origin_y)
            tile = self.tiles[tile_idx]
            th, tw = tile.shape[:2]
            canvas[oy:oy + th, ox:ox + tw] = tile
            cv_draw_border(canvas, ox, oy, tw, th)

        if dragging_pos is not None and drag_tile_img is not None and drag_px is not None:
            dx, dy = drag_px
            tile = drag_tile_img
            th, tw = tile.shape[:2]
            x1 = max(0, dx - tw // 2)
            y1 = max(0, dy - th // 2)
            x2 = min(canvas.shape[1], x1 + tw)
            y2 = min(canvas.shape[0], y1 + th)
            tw2 = x2 - x1
            th2 = y2 - y1
            if tw2 > 0 and th2 > 0:
                canvas[y1:y2, x1:x2] = tile[:th2, :tw2]


def cv_draw_border(canvas, x, y, w, h, color=(50, 50, 50), thickness=2):
    import cv2
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, thickness)
