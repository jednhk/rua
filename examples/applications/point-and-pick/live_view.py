"""Live window for fast_pick: shows the tracker's annotated wrist frame. Q or Esc closes it."""

import time
from pathlib import Path

import cv2

VIEW = Path(__file__).resolve().parent / "runs" / "fast_pick" / "live_view.jpg"
cv2.namedWindow("fast pick: live tracking", cv2.WINDOW_NORMAL)
cv2.resizeWindow("fast pick: live tracking", 960, 540)
last = 0.0
while True:
    try:
        mtime = VIEW.stat().st_mtime
        if mtime != last:
            image = cv2.imread(str(VIEW))
            if image is not None:
                if time.time() - mtime > 1.0:
                    cv2.putText(
                        image,
                        "STALE (tracker not running)",
                        (15, 700),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 0, 255),
                        3,
                    )
                cv2.imshow("fast pick: live tracking", image)
                last = mtime
    except FileNotFoundError:
        pass
    if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
        break
