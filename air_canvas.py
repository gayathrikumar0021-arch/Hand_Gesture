from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from gesture_engine import GestureState, HandGestureEngine


class AirCanvasApp:
    """Interactive Air Canvas driven by HandGestureEngine."""

    PALETTE: List[Tuple[str, Tuple[int, int, int]]] = [
        ("BLUE", (255, 90, 0)),
        ("GREEN", (0, 200, 70)),
        ("RED", (40, 40, 235)),
        ("YELLOW", (0, 220, 240)),
        ("PURPLE", (210, 60, 180)),
    ]

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        brush_size: int = 8,
        eraser_size: int = 45,
        save_dir: str = r"D:\Hand_Gesture_Canvas\saved_drawings",
    ) -> None:
        self.width = width
        self.height = height
        self.brush_size = brush_size
        self.eraser_size = eraser_size
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.color_idx = 0
        self.prev_pt: Optional[Tuple[int, int]] = None
        self.header_h = 75

    @property
    def active_color(self) -> Tuple[int, int, int]:
        return self.PALETTE[self.color_idx][1]

    def _draw_toolbar(self, frame: np.ndarray) -> None:
        cv2.rectangle(frame, (0, 0), (self.width, self.header_h), (30, 30, 35), -1)
        slot_w = self.width // len(self.PALETTE)

        for idx, (name, bgr) in enumerate(self.PALETTE):
            x1 = idx * slot_w + 10
            x2 = (idx + 1) * slot_w - 10
            y1, y2 = 12, self.header_h - 12
            cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, -1)

            if idx == self.color_idx:
                cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (255, 255, 255), 3)

            cv2.putText(
                frame,
                name,
                (x1 + 12, y2 - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

    def _check_palette_selection(self, pt: Tuple[int, int]) -> None:
        x, y = pt
        if y <= self.header_h:
            slot_w = self.width // len(self.PALETTE)
            selected = min(max(x // slot_w, 0), len(self.PALETTE) - 1)
            self.color_idx = selected

    def _update_canvas(self, state: GestureState) -> None:
        if not state.detected or state.index_pos is None:
            self.prev_pt = None
            return

        pt = state.index_pos

        if state.mode == "CLEAR":
            self.canvas[:] = 0
            self.prev_pt = None
            return

        if state.mode == "HOVER":
            self.prev_pt = None
            self._check_palette_selection(pt)
            return

        if state.mode == "DRAW":
            if pt[1] <= self.header_h:
                self.prev_pt = None
                self._check_palette_selection(pt)
                return
            if self.prev_pt is not None:
                cv2.line(
                    self.canvas, self.prev_pt, pt, self.active_color, self.brush_size
                )
            self.prev_pt = pt
            return

        if state.mode == "ERASE":
            if self.prev_pt is not None:
                cv2.line(self.canvas, self.prev_pt, pt, (0, 0, 0), self.eraser_size)
            cv2.circle(self.canvas, pt, self.eraser_size // 2, (0, 0, 0), -1)
            self.prev_pt = pt
            return

        self.prev_pt = None

    def _compose_view(self, frame: np.ndarray, state: GestureState) -> np.ndarray:
        # Blend non-black canvas strokes onto the mirrored webcam feed
        gray_canvas = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)

        bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
        combined = cv2.add(bg, fg)

        self._draw_toolbar(combined)

        if state.detected and state.index_pos is not None:
            cursor_color = (
                (0, 0, 0)
                if state.mode == "ERASE"
                else (255, 255, 255)
                if state.mode == "HOVER"
                else self.active_color
            )
            radius = self.eraser_size // 2 if state.mode == "ERASE" else 8
            cv2.circle(combined, state.index_pos, radius, cursor_color, 2)

        hud = (
            f"Backend: {state.backend} | Mode: {state.mode} | "
            f"Fingers: {state.fingers} | [s] Save  [c] Clear  [q] Quit"
        )
        cv2.putText(
            combined,
            hud,
            (20, self.height - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            2,
        )
        return combined

    def save_drawing(self) -> Path:
        existing = list(self.save_dir.glob("canvas_*.png"))
        out_path = self.save_dir / f"canvas_{len(existing) + 1:03d}.png"
        cv2.imwrite(str(out_path), self.canvas)
        return out_path

    def run(self, camera_index: int = 0, prefer_mediapipe: bool = True) -> None:
        engine = HandGestureEngine(prefer_mediapipe=prefer_mediapipe)
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        if not cap.isOpened():
            engine.close()
            raise RuntimeError(f"Could not open webcam index {camera_index}.")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                frame = cv2.resize(frame, (self.width, self.height))

                annotated, state = engine.process_frame(frame, draw_landmarks=True)
                self._update_canvas(state)
                view = self._compose_view(annotated, state)

                cv2.imshow("Hand Gesture Air Canvas", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    self.canvas[:] = 0
                elif key == ord("s"):
                    saved_file = self.save_drawing()
                    print("Saved canvas to:", saved_file)
        finally:
            cap.release()
            cv2.destroyAllWindows()
            engine.close()


if __name__ == "__main__":
    app = AirCanvasApp()
    app.run(camera_index=0, prefer_mediapipe=True)