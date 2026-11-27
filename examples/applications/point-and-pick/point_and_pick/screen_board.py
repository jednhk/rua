"""Show the calibration board full-screen on this computer's display.

Use this when there is no printer: the screen is the board. The board is drawn
once and never moves. Status text and a small camera preview go in the panel
beside it, so they never cover the pattern.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

from point_and_pick.charuco_board import BoardSpec

WINDOW = "calibration board"
PANEL_BACKGROUND = 40


class ScreenBoard:
    def __init__(self, spec: BoardSpec) -> None:
        width, height = _open_full_screen_window()

        # One square per sixth of the screen height leaves half a square of white
        # quiet zone above and below the 5-square board.
        self.square_px = height // (spec.squares_y + 1)
        quiet_px = self.square_px // 2
        board_width = spec.squares_x * self.square_px + 2 * quiet_px
        board_height = spec.squares_y * self.square_px + 2 * quiet_px
        board = spec.build().generateImage(
            (board_width, board_height), marginSize=quiet_px
        )

        self._canvas = np.full((height, width, 3), PANEL_BACKGROUND, dtype=np.uint8)
        top = (height - board_height) // 2
        self._canvas[top : top + board_height, :board_width] = cv2.cvtColor(
            board, cv2.COLOR_GRAY2BGR
        )
        self._panel_left = board_width + 10
        self._panel_width = width - self._panel_left - 10

    def show(
        self,
        lines: list[str],
        color: tuple[int, int, int],
        camera_image: NDArray[np.uint8] | None = None,
    ) -> None:
        frame = self._canvas.copy()
        for row, text in enumerate(lines):
            cv2.putText(
                frame,
                text,
                (self._panel_left, 40 + 32 * row),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )
        if camera_image is not None and self._panel_width > 100:
            scale = self._panel_width / camera_image.shape[1]
            thumbnail = cv2.resize(camera_image, None, fx=scale, fy=scale)
            top = 40 + 32 * len(lines) + 10
            bottom = min(top + thumbnail.shape[0], frame.shape[0])
            frame[
                top:bottom, self._panel_left : self._panel_left + thumbnail.shape[1]
            ] = thumbnail[: bottom - top]
        cv2.imshow(WINDOW, frame)


def _open_full_screen_window() -> tuple[int, int]:
    placeholder = np.full((480, 640, 3), PANEL_BACKGROUND, dtype=np.uint8)
    # FREERATIO makes the image fill the window, so the reported size is the
    # window's and the canvas built at that size is shown 1:1, keeping squares square.
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
    # On Wayland (Qt), a full-screen request made before the window is first
    # shown is ignored, so show it, then ask.
    cv2.imshow(WINDOW, placeholder)
    cv2.waitKey(300)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # The window manager applies full-screen asynchronously; wait until it has.
    for _ in range(40):
        cv2.imshow(WINDOW, placeholder)
        cv2.waitKey(50)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN) == 1.0:
            _, _, width, height = cv2.getWindowImageRect(WINDOW)
            if width > 640:
                return width, height
    raise RuntimeError(
        "The board window did not go full-screen. Try QT_QPA_PLATFORM=xcb, or print "
        "the board from the `board` command instead."
    )
