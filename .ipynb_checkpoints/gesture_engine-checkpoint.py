from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp

    _MP_AVAILABLE = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
except Exception:
    mp = None
    _MP_AVAILABLE = False


@dataclass
class GestureState:
    detected: bool = False
    index_pos: Optional[Tuple[int, int]] = None
    fingers: Tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
    mode: str = "NONE"  # "DRAW", "HOVER", "ERASE", "CLEAR", "NONE"
    backend: str = "OPENCV_FALLBACK"


class HandGestureEngine:
    """Tracks hand position and finger states for Air Canvas control."""

    TIP_IDS = [4, 8, 12, 16, 20]
    PIP_IDS = [3, 6, 10, 14, 18]

    def __init__(
        self,
        max_num_hands: int = 1,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.6,
        smoothing: float = 0.45,
        prefer_mediapipe: bool = True,
    ) -> None:
        self.smoothing = float(np.clip(smoothing, 0.05, 0.95))
        self._smooth_pt: Optional[Tuple[float, float]] = None
        self._use_mp = bool(prefer_mediapipe and _MP_AVAILABLE)
        self._hands = None
        self._mp_draw = None

        if self._use_mp:
            try:
                self._hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=max_num_hands,
                    min_detection_confidence=detection_confidence,
                    min_tracking_confidence=tracking_confidence,
                )
                self._mp_draw = mp.solutions.drawing_utils
                self.backend = "MEDIAPIPE"
            except Exception:
                self._use_mp = False
                self.backend = "OPENCV_FALLBACK"
        else:
            self.backend = "OPENCV_FALLBACK"

    def _smooth_coord(self, pt: Tuple[int, int]) -> Tuple[int, int]:
        x, y = float(pt[0]), float(pt[1])
        if self._smooth_pt is None:
            self._smooth_pt = (x, y)
        else:
            sx = self._smooth_pt[0] * (1.0 - self.smoothing) + x * self.smoothing
            sy = self._smooth_pt[1] * (1.0 - self.smoothing) + y * self.smoothing
            self._smooth_pt = (sx, sy)
        return int(round(self._smooth_pt[0])), int(round(self._smooth_pt[1]))

    @staticmethod
    def _classify_mode(fingers: Tuple[int, int, int, int, int]) -> str:
        _, idx, mid, ring, pinky = fingers
        extended_count = sum(fingers)

        if extended_count >= 4:
            return "ERASE"
        if extended_count == 0:
            return "CLEAR"
        if idx == 1 and mid == 0 and ring == 0 and pinky == 0:
            return "DRAW"
        if idx == 1 and mid == 1 and ring == 0 and pinky == 0:
            return "HOVER"
        return "HOVER"

    def _process_mediapipe(
        self, frame_bgr: np.ndarray, draw_landmarks: bool
    ) -> Tuple[np.ndarray, GestureState]:
        h, w, _ = frame_bgr.shape
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        if not results.multi_hand_landmarks:
            self._smooth_pt = None
            return frame_bgr, GestureState(detected=False, backend="MEDIAPIPE")

        hand_lms = results.multi_hand_landmarks[0]
        if draw_landmarks and self._mp_draw is not None:
            self._mp_draw.draw_landmarks(
                frame_bgr, hand_lms, mp.solutions.hands.HAND_CONNECTIONS
            )

        lm = hand_lms.landmark
        # Thumb check using horizontal offset relative to IP joint
        thumb_open = 1 if abs(lm[4].x - lm[3].x) > 0.04 else 0
        other_open = [
            1 if lm[tip].y < lm[pip].y - 0.02 else 0
            for tip, pip in zip(self.TIP_IDS[1:], self.PIP_IDS[1:])
        ]
        fingers = (thumb_open, other_open[0], other_open[1], other_open[2], other_open[3])

        raw_x = int(lm[8].x * w)
        raw_y = int(lm[8].y * h)
        pos = self._smooth_coord((raw_x, raw_y))
        mode = self._classify_mode(fingers)

        return frame_bgr, GestureState(
            detected=True,
            index_pos=pos,
            fingers=fingers,
            mode=mode,
            backend="MEDIAPIPE",
        )
        def _process_opencv_fallback(
        self, frame_bgr: np.ndarray, draw_landmarks: bool
    ) -> Tuple[np.ndarray, GestureState]:
        """Stricter OpenCV fallback that filters out large, thin, edge-touching, or blocky objects."""
        h, w, _ = frame_bgr.shape
        frame_area = float(h * w)

        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        # Tighter skin range to reduce false positives on background objects
        lower = np.array([35, 138, 82], dtype=np.uint8)
        upper = np.array([245, 168, 122], dtype=np.uint8)
        mask = cv2.inRange(ycrcb, lower, upper)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        valid_hands: List[np.ndarray] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 6000.0 or area > 0.35 * frame_area:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw <= 0 or bh <= 0:
                continue

            # Ignore blobs touching the outer frame edges (often faces/clothing)
            if bx <= 5 or by <= 5 or (bx + bw) >= (w - 5) or (by + bh) >= (h - 5):
                continue

            aspect = bw / float(bh)
            extent = area / float(bw * bh)

            # Reject very thin sticks/lines and overly solid rectangular blocks
            if not (0.35 <= aspect <= 2.2):
                continue
            if not (0.22 <= extent <= 0.78):
                continue

            valid_hands.append(cnt)

        if not valid_hands:
            self._smooth_pt = None
            return frame_bgr, GestureState(detected=False, backend="OPENCV_FALLBACK")

        hand_cnt = max(valid_hands, key=cv2.contourArea)

        top_idx = int(hand_cnt[:, :, 1].argmin())
        top_x, top_y = hand_cnt[top_idx][0]
        pos = self._smooth_coord((int(top_x), int(top_y)))

        hull = cv2.convexHull(hand_cnt, returnPoints=False)
        defects = None
        if hull is not None and len(hull) > 3:
            defects = cv2.convexityDefects(hand_cnt, hull)

        finger_gaps = 0
        if defects is not None and defects.size > 0:
            rows = defects.reshape(-1, 4)
            for _, _, far_idx, depth in rows:
                if int(depth) > 4500:
                    finger_gaps += 1

        if finger_gaps >= 3:
            fingers = (1, 1, 1, 1, 1)
        elif finger_gaps == 2:
            fingers = (0, 1, 1, 1, 0)
        elif finger_gaps == 1:
            fingers = (0, 1, 1, 0, 0)
        else:
            fingers = (0, 1, 0, 0, 0)

        if draw_landmarks:
            cv2.drawContours(frame_bgr, [hand_cnt], -1, (0, 255, 180), 2)

        mode = self._classify_mode(fingers)
        return frame_bgr, GestureState(
            detected=True,
            index_pos=pos,
            fingers=fingers,
            mode=mode,
            backend="OPENCV_FALLBACK",
        )

    
    def process_frame(
        self, frame_bgr: np.ndarray, draw_landmarks: bool = True
    ) -> Tuple[np.ndarray, GestureState]:
        if self._use_mp and self._hands is not None:
            return self._process_mediapipe(frame_bgr, draw_landmarks)
        return self._process_opencv_fallback(frame_bgr, draw_landmarks)

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None