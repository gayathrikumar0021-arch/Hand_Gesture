import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import winsound

    _WINSOUND_AVAILABLE = True
except ImportError:
    winsound = None
    _WINSOUND_AVAILABLE = False

from gesture_engine import HandGestureEngine


class WindowsSoundCue:
    """Non-blocking Windows sound cues with automatic MessageBeep fallback."""

    def __init__(self, sound_dir: str = r"D:\basic python\Hand_Gesture_canvas\sounds") -> None:
        self.base_dir = Path(sound_dir)
        self._files: Dict[str, Path] = {
            "catch": self.base_dir / "catch.wav",
            "powerup": self.base_dir / "powerup.wav",
            "shield_block": self.base_dir / "shield_block.wav",
            "hit": self.base_dir / "hit.wav",
            "game_over": self.base_dir / "game_over.wav",
        }
        self._beep_map: Dict[str, int] = {
            "catch": getattr(winsound, "MB_OK", 0) if _WINSOUND_AVAILABLE else 0,
            "powerup": getattr(winsound, "MB_ICONASTERISK", 0) if _WINSOUND_AVAILABLE else 0,
            "shield_block": getattr(winsound, "MB_ICONEXCLAMATION", 0) if _WINSOUND_AVAILABLE else 0,
            "hit": getattr(winsound, "MB_ICONHAND", 0) if _WINSOUND_AVAILABLE else 0,
            "game_over": getattr(winsound, "MB_ICONHAND", 0) if _WINSOUND_AVAILABLE else 0,
        }

    def play(self, cue: str) -> None:
        if not _WINSOUND_AVAILABLE:
            return
        wav_path = self._files.get(cue)
        if wav_path is not None and wav_path.is_file():
            flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
            winsound.PlaySound(str(wav_path), flags)
            return
        try:
            winsound.MessageBeep(self._beep_map.get(cue, 0))
        except RuntimeError:
            pass


@dataclass
class FallingEntity:
    x: float
    y: float
    radius: int
    speed: float
    kind: str  # "CATCH", "HAZARD", "SHIELD", or "SLOW"


class GestureCatchDodgeGame:
    """Hand-gesture catch-and-dodge mini-game with power-ups and Windows sound cues."""

    SLOW_DURATION = 5.0
    SLOW_FACTOR = 0.45

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        start_lives: int = 3,
        catcher_radius: int = 42,
        sound_dir: str = r"D:\basic python\Hand_Gesture_canvas\sounds",
    ) -> None:
        self.width = width
        self.height = height
        self.start_lives = start_lives
        self.catcher_radius = catcher_radius
        self.sound = WindowsSoundCue(sound_dir=sound_dir)

        self.score = 0
        self.best_score = 0
        self.lives = start_lives
        self.level = 1
        self.game_over = False

        self.shield_active = False
        self.slow_until = 0.0

        self.catcher_pos: Tuple[int, int] = (self.width // 2, self.height - 110)
        self.entities: List[FallingEntity] = []
        self._last_spawn_time = 0.0

    def reset(self) -> None:
        self.score = 0
        self.lives = self.start_lives
        self.level = 1
        self.game_over = False
        self.shield_active = False
        self.slow_until = 0.0
        self.catcher_pos = (self.width // 2, self.height - 110)
        self.entities.clear()
        self._last_spawn_time = time.perf_counter()

    def is_slow_active(self, now: Optional[float] = None) -> bool:
        current = time.perf_counter() if now is None else now
        return current < self.slow_until

    def _update_level(self) -> None:
        self.level = 1 + (self.score // 50)

    def _spawn_interval(self) -> float:
        return max(0.32, 1.15 - (self.level - 1) * 0.11)

    def _spawn_entity(self) -> None:
        roll = random.random()
        hazard_prob = min(0.42, 0.18 + (self.level - 1) * 0.035)
        shield_prob = 0.08 if not self.shield_active else 0.0
        slow_prob = 0.08

        if roll < hazard_prob:
            kind = "HAZARD"
            radius = random.randint(22, 30)
        elif roll < hazard_prob + shield_prob:
            kind = "SHIELD"
            radius = 23
        elif roll < hazard_prob + shield_prob + slow_prob:
            kind = "SLOW"
            radius = 23
        else:
            kind = "CATCH"
            radius = random.randint(20, 28)

        margin = radius + 30
        x = float(random.randint(margin, max(margin + 10, self.width - margin)))
        base_speed = random.uniform(190.0, 310.0) + (self.level - 1) * 45.0

        self.entities.append(
            FallingEntity(
                x=x,
                y=float(-radius),
                radius=radius,
                speed=base_speed,
                kind=kind,
            )
        )

    def update(self, dt: float, hand_pos: Optional[Tuple[int, int]]) -> None:
        if self.game_over:
            return

        now = time.perf_counter()
        speed_scale = self.SLOW_FACTOR if self.is_slow_active(now) else 1.0

        if hand_pos is not None:
            cx = int(np.clip(hand_pos[0], self.catcher_radius, self.width - self.catcher_radius))
            cy = int(np.clip(hand_pos[1], 90, self.height - self.catcher_radius))
            self.catcher_pos = (cx, cy)

        if now - self._last_spawn_time >= self._spawn_interval():
            self._spawn_entity()
            self._last_spawn_time = now

        remaining: List[FallingEntity] = []
        cx, cy = self.catcher_pos

        for ent in self.entities:
            ent.y += ent.speed * speed_scale * dt

            dist = float(np.hypot(ent.x - cx, ent.y - cy))
            hit_catcher = dist <= (ent.radius + self.catcher_radius)

            if hit_catcher:
                if ent.kind == "CATCH":
                    self.score += 10
                    if self.score > self.best_score:
                        self.best_score = self.score
                    self._update_level()
                    self.sound.play("catch")
                elif ent.kind == "SHIELD":
                    self.shield_active = True
                    self.sound.play("powerup")
                elif ent.kind == "SLOW":
                    self.slow_until = max(self.slow_until, now) + self.SLOW_DURATION
                    self.sound.play("powerup")
                else:  # HAZARD
                    if self.shield_active:
                        self.shield_active = False
                        self.sound.play("shield_block")
                    else:
                        self.lives -= 1
                        if self.lives <= 0:
                            self.lives = 0
                            self.game_over = True
                            self.sound.play("game_over")
                        else:
                            self.sound.play("hit")
                continue

            if ent.y - ent.radius <= self.height:
                remaining.append(ent)

        self.entities = remaining

    def render(self, frame: np.ndarray, backend_name: str, hand_detected: bool) -> np.ndarray:
        canvas = frame.copy()
        now = time.perf_counter()
        slow_rem = max(0.0, self.slow_until - now)

        for ent in self.entities:
            center = (int(ent.x), int(ent.y))
            if ent.kind == "CATCH":
                cv2.circle(canvas, center, ent.radius, (0, 220, 255), -1)
                cv2.circle(canvas, center, ent.radius, (255, 255, 255), 2)
            elif ent.kind == "SHIELD":
                cv2.circle(canvas, center, ent.radius, (80, 230, 90), -1)
                cv2.circle(canvas, center, ent.radius, (255, 255, 255), 2)
                cv2.putText(
                    canvas, "S", (center[0] - 6, center[1] + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 25, 20), 2
                )
            elif ent.kind == "SLOW":
                cv2.circle(canvas, center, ent.radius, (220, 110, 180), -1)
                cv2.circle(canvas, center, ent.radius, (255, 255, 255), 2)
                cv2.putText(
                    canvas, "T", (center[0] - 5, center[1] + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
                )
            else:
                cv2.circle(canvas, center, ent.radius, (45, 45, 235), -1)
                cv2.circle(canvas, center, ent.radius, (180, 180, 255), 2)

        # Catcher ring + active shield aura
        ring_color = (0, 255, 140) if hand_detected else (160, 160, 160)
        cv2.circle(canvas, self.catcher_pos, self.catcher_radius, ring_color, 3)
        if self.shield_active:
            cv2.circle(canvas, self.catcher_pos, self.catcher_radius + 8, (90, 255, 110), 2)
        cv2.circle(canvas, self.catcher_pos, 6, (255, 255, 255), -1)

        # Top HUD bar
        cv2.rectangle(canvas, (0, 0), (self.width, 64), (25, 25, 30), -1)
        status_bits = [
            f"Score: {self.score}",
            f"Best: {self.best_score}",
            f"Level: {self.level}",
            f"Lives: {self.lives}",
        ]
        if self.shield_active:
            status_bits.append("SHIELD: ON")
        if slow_rem > 0.0:
            status_bits.append(f"SLOW: {slow_rem:.1f}s")

        hud_left = "   ".join(status_bits)
        hud_right = f"{backend_name} | [r] Restart  [q] Quit"

        cv2.putText(
            canvas, hud_left, (20, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2
        )
        cv2.putText(
            canvas,
            hud_right,
            (max(20, self.width - 420), 41),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (210, 220, 230),
            2,
        )

        cv2.putText(
            canvas,
            "Cyan = +10   [S] Green = Shield   [T] Violet = Slow-Mo   Red = Hazard",
            (20, self.height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (240, 240, 240),
            2,
        )

        if self.game_over:
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, 0), (self.width, self.height), (15, 15, 20), -1)
            canvas = cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0)

            msg = "GAME OVER"
            sub = f"Final Score: {self.score} (Best: {self.best_score})  |  Press [r] to Play Again or [q] to Quit"
            cv2.putText(
                canvas,
                msg,
                (self.width // 2 - 190, self.height // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.8,
                (60, 80, 255),
                4,
            )
            cv2.putText(
                canvas,
                sub,
                (self.width // 2 - 390, self.height // 2 + 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

        return canvas

    def run(self, camera_index: int = 0, prefer_mediapipe: bool = True) -> None:
        engine = HandGestureEngine(prefer_mediapipe=prefer_mediapipe)
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        if not cap.isOpened():
            engine.close()
            raise RuntimeError(f"Could not open webcam index {camera_index}.")

        self.reset()
        prev_time = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                frame = cv2.resize(frame, (self.width, self.height))

                now = time.perf_counter()
                dt = min(0.05, max(0.001, now - prev_time))
                prev_time = now

                annotated, state = engine.process_frame(frame, draw_landmarks=True)
                hand_pt = state.index_pos if state.detected else None
                self.update(dt, hand_pt)

                view = self.render(annotated, state.backend, state.detected)
                cv2.imshow("Gesture Catch & Dodge", view)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    self.reset()
                    prev_time = time.perf_counter()
        finally:
            cap.release()
            cv2.destroyAllWindows()
            engine.close()


if __name__ == "__main__":
    game = GestureCatchDodgeGame(width=1280, height=720)
    game.run(camera_index=0, prefer_mediapipe=True)import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import winsound

    _WINSOUND_AVAILABLE = True
except ImportError:
    winsound = None
    _WINSOUND_AVAILABLE = False

from gesture_engine import HandGestureEngine


class WindowsSoundCue:
    """Non-blocking Windows sound cues with automatic MessageBeep fallback."""

    def __init__(self, sound_dir: str = r"D:\basic python\Hand_Gesture_canvas\sounds") -> None:
        self.base_dir = Path(sound_dir)
        self._files: Dict[str, Path] = {
            "catch": self.base_dir / "catch.wav",
            "powerup": self.base_dir / "powerup.wav",
            "shield_block": self.base_dir / "shield_block.wav",
            "hit": self.base_dir / "hit.wav",
            "game_over": self.base_dir / "game_over.wav",
        }
        self._beep_map: Dict[str, int] = {
            "catch": getattr(winsound, "MB_OK", 0) if _WINSOUND_AVAILABLE else 0,
            "powerup": getattr(winsound, "MB_ICONASTERISK", 0) if _WINSOUND_AVAILABLE else 0,
            "shield_block": getattr(winsound, "MB_ICONEXCLAMATION", 0) if _WINSOUND_AVAILABLE else 0,
            "hit": getattr(winsound, "MB_ICONHAND", 0) if _WINSOUND_AVAILABLE else 0,
            "game_over": getattr(winsound, "MB_ICONHAND", 0) if _WINSOUND_AVAILABLE else 0,
        }

    def play(self, cue: str) -> None:
        if not _WINSOUND_AVAILABLE:
            return
        wav_path = self._files.get(cue)
        if wav_path is not None and wav_path.is_file():
            flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
            winsound.PlaySound(str(wav_path), flags)
            return
        try:
            winsound.MessageBeep(self._beep_map.get(cue, 0))
        except RuntimeError:
            pass


@dataclass
class FallingEntity:
    x: float
    y: float
    radius: int
    speed: float
    kind: str  # "CATCH", "HAZARD", "SHIELD", or "SLOW"


class GestureCatchDodgeGame:
    """Hand-gesture catch-and-dodge mini-game with power-ups and Windows sound cues."""

    SLOW_DURATION = 5.0
    SLOW_FACTOR = 0.45

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        start_lives: int = 3,
        catcher_radius: int = 42,
        sound_dir: str = r"D:\basic python\Hand_Gesture_canvas\sounds",
    ) -> None:
        self.width = width
        self.height = height
        self.start_lives = start_lives
        self.catcher_radius = catcher_radius
        self.sound = WindowsSoundCue(sound_dir=sound_dir)

        self.score = 0
        self.best_score = 0
        self.lives = start_lives
        self.level = 1
        self.game_over = False

        self.shield_active = False
        self.slow_until = 0.0

        self.catcher_pos: Tuple[int, int] = (self.width // 2, self.height - 110)
        self.entities: List[FallingEntity] = []
        self._last_spawn_time = 0.0

    def reset(self) -> None:
        self.score = 0
        self.lives = self.start_lives
        self.level = 1
        self.game_over = False
        self.shield_active = False
        self.slow_until = 0.0
        self.catcher_pos = (self.width // 2, self.height - 110)
        self.entities.clear()
        self._last_spawn_time = time.perf_counter()

    def is_slow_active(self, now: Optional[float] = None) -> bool:
        current = time.perf_counter() if now is None else now
        return current < self.slow_until

    def _update_level(self) -> None:
        self.level = 1 + (self.score // 50)

    def _spawn_interval(self) -> float:
        return max(0.32, 1.15 - (self.level - 1) * 0.11)

    def _spawn_entity(self) -> None:
        roll = random.random()
        hazard_prob = min(0.42, 0.18 + (self.level - 1) * 0.035)
        shield_prob = 0.08 if not self.shield_active else 0.0
        slow_prob = 0.08

        if roll < hazard_prob:
            kind = "HAZARD"
            radius = random.randint(22, 30)
        elif roll < hazard_prob + shield_prob:
            kind = "SHIELD"
            radius = 23
        elif roll < hazard_prob + shield_prob + slow_prob:
            kind = "SLOW"
            radius = 23
        else:
            kind = "CATCH"
            radius = random.randint(20, 28)

        margin = radius + 30
        x = float(random.randint(margin, max(margin + 10, self.width - margin)))
        base_speed = random.uniform(190.0, 310.0) + (self.level - 1) * 45.0

        self.entities.append(
            FallingEntity(
                x=x,
                y=float(-radius),
                radius=radius,
                speed=base_speed,
                kind=kind,
            )
        )

    def update(self, dt: float, hand_pos: Optional[Tuple[int, int]]) -> None:
        if self.game_over:
            return

        now = time.perf_counter()
        speed_scale = self.SLOW_FACTOR if self.is_slow_active(now) else 1.0

        if hand_pos is not None:
            cx = int(np.clip(hand_pos[0], self.catcher_radius, self.width - self.catcher_radius))
            cy = int(np.clip(hand_pos[1], 90, self.height - self.catcher_radius))
            self.catcher_pos = (cx, cy)

        if now - self._last_spawn_time >= self._spawn_interval():
            self._spawn_entity()
            self._last_spawn_time = now

        remaining: List[FallingEntity] = []
        cx, cy = self.catcher_pos

        for ent in self.entities:
            ent.y += ent.speed * speed_scale * dt

            dist = float(np.hypot(ent.x - cx, ent.y - cy))
            hit_catcher = dist <= (ent.radius + self.catcher_radius)

            if hit_catcher:
                if ent.kind == "CATCH":
                    self.score += 10
                    if self.score > self.best_score:
                        self.best_score = self.score
                    self._update_level()
                    self.sound.play("catch")
                elif ent.kind == "SHIELD":
                    self.shield_active = True
                    self.sound.play("powerup")
                elif ent.kind == "SLOW":
                    self.slow_until = max(self.slow_until, now) + self.SLOW_DURATION
                    self.sound.play("powerup")
                else:  # HAZARD
                    if self.shield_active:
                        self.shield_active = False
                        self.sound.play("shield_block")
                    else:
                        self.lives -= 1
                        if self.lives <= 0:
                            self.lives = 0
                            self.game_over = True
                            self.sound.play("game_over")
                        else:
                            self.sound.play("hit")
                continue

            if ent.y - ent.radius <= self.height:
                remaining.append(ent)

        self.entities = remaining

    def render(self, frame: np.ndarray, backend_name: str, hand_detected: bool) -> np.ndarray:
        canvas = frame.copy()
        now = time.perf_counter()
        slow_rem = max(0.0, self.slow_until - now)

        for ent in self.entities:
            center = (int(ent.x), int(ent.y))
            if ent.kind == "CATCH":
                cv2.circle(canvas, center, ent.radius, (0, 220, 255), -1)
                cv2.circle(canvas, center, ent.radius, (255, 255, 255), 2)
            elif ent.kind == "SHIELD":
                cv2.circle(canvas, center, ent.radius, (80, 230, 90), -1)
                cv2.circle(canvas, center, ent.radius, (255, 255, 255), 2)
                cv2.putText(
                    canvas, "S", (center[0] - 6, center[1] + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 25, 20), 2
                )
            elif ent.kind == "SLOW":
                cv2.circle(canvas, center, ent.radius, (220, 110, 180), -1)
                cv2.circle(canvas, center, ent.radius, (255, 255, 255), 2)
                cv2.putText(
                    canvas, "T", (center[0] - 5, center[1] + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
                )
            else:
                cv2.circle(canvas, center, ent.radius, (45, 45, 235), -1)
                cv2.circle(canvas, center, ent.radius, (180, 180, 255), 2)

        # Catcher ring + active shield aura
        ring_color = (0, 255, 140) if hand_detected else (160, 160, 160)
        cv2.circle(canvas, self.catcher_pos, self.catcher_radius, ring_color, 3)
        if self.shield_active:
            cv2.circle(canvas, self.catcher_pos, self.catcher_radius + 8, (90, 255, 110), 2)
        cv2.circle(canvas, self.catcher_pos, 6, (255, 255, 255), -1)

        # Top HUD bar
        cv2.rectangle(canvas, (0, 0), (self.width, 64), (25, 25, 30), -1)
        status_bits = [
            f"Score: {self.score}",
            f"Best: {self.best_score}",
            f"Level: {self.level}",
            f"Lives: {self.lives}",
        ]
        if self.shield_active:
            status_bits.append("SHIELD: ON")
        if slow_rem > 0.0:
            status_bits.append(f"SLOW: {slow_rem:.1f}s")

        hud_left = "   ".join(status_bits)
        hud_right = f"{backend_name} | [r] Restart  [q] Quit"

        cv2.putText(
            canvas, hud_left, (20, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2
        )
        cv2.putText(
            canvas,
            hud_right,
            (max(20, self.width - 420), 41),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (210, 220, 230),
            2,
        )

        cv2.putText(
            canvas,
            "Cyan = +10   [S] Green = Shield   [T] Violet = Slow-Mo   Red = Hazard",
            (20, self.height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (240, 240, 240),
            2,
        )

        if self.game_over:
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, 0), (self.width, self.height), (15, 15, 20), -1)
            canvas = cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0)

            msg = "GAME OVER"
            sub = f"Final Score: {self.score} (Best: {self.best_score})  |  Press [r] to Play Again or [q] to Quit"
            cv2.putText(
                canvas,
                msg,
                (self.width // 2 - 190, self.height // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.8,
                (60, 80, 255),
                4,
            )
            cv2.putText(
                canvas,
                sub,
                (self.width // 2 - 390, self.height // 2 + 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

        return canvas

    def run(self, camera_index: int = 0, prefer_mediapipe: bool = True) -> None:
        engine = HandGestureEngine(prefer_mediapipe=prefer_mediapipe)
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        if not cap.isOpened():
            engine.close()
            raise RuntimeError(f"Could not open webcam index {camera_index}.")

        self.reset()
        prev_time = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                frame = cv2.resize(frame, (self.width, self.height))

                now = time.perf_counter()
                dt = min(0.05, max(0.001, now - prev_time))
                prev_time = now

                annotated, state = engine.process_frame(frame, draw_landmarks=True)
                hand_pt = state.index_pos if state.detected else None
                self.update(dt, hand_pt)

                view = self.render(annotated, state.backend, state.detected)
                cv2.imshow("Gesture Catch & Dodge", view)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    self.reset()
                    prev_time = time.perf_counter()
        finally:
            cap.release()
            cv2.destroyAllWindows()
            engine.close()


if __name__ == "__main__":
    game = GestureCatchDodgeGame(width=1280, height=720)
    game.run(camera_index=0, prefer_mediapipe=True)