"""Make a synthetic video with a known stiff area, process it and save a picture."""
import cv2
import numpy as np

from simulate import make_case
from stiffness import process


def make_video(path, seed=3, snr_db=20, frames=60, pressed=0.03):
    """Press and release the tissue twice."""
    strains = pressed * (0.5 - 0.5 * np.cos(np.linspace(0, 4 * np.pi, frames)))
    case = make_case(seed, snr_db, strains=strains)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, case.frames.shape[:0:-1])
    for frame in case.frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    return case


if __name__ == "__main__":
    case = make_video("demo-input.mp4")
    process("demo-input.mp4", "demo-output.mp4")
    pictures = []
    for name in ("demo-input.mp4", "demo-output.mp4"):
        video = cv2.VideoCapture(name)
        shown = None
        while True:
            ok, frame = video.read()
            if not ok:
                break
            shown = frame
        shown = cv2.resize(shown, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        mask = cv2.resize(case.inclusion.astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        edges, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(shown, edges, -1, (255, 255, 255), 2)
        pictures.append(shown)
    cv2.imwrite("demo.png", np.hstack([pictures[0], np.full((480, 12, 3), 255, np.uint8), pictures[1]]))
