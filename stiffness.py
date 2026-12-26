"""Show stiff areas in an ultrasound video recorded while the tissue is pressed.

    python stiffness.py input.mp4 output.mp4 --roi 40 60 200 160

The program follows the tissue inside the region of interest from frame to frame,
computes how much each area is deformed, and draws the result over the video.
Red areas are deformed less than the rest of the region, blue areas more.
"""
import argparse

import cv2
import numpy as np

STRAIN_WINDOW = 21   # rows used to fit one strain value
MIN_STRAIN = 0.004   # below this the tissue is not pressed enough to say anything
EDGE = 16            # pixels at the border of the region where strain is not reliable
MEMORY = 0.9         # share of the previous map that is kept in the next one


def axial_strain(displacement):
    """Slope of the movement along depth: a least-squares line in a window."""
    half = STRAIN_WINDOW // 2
    x = np.arange(-half, half + 1, dtype=np.float32)
    kernel = (x / (x ** 2).sum()).reshape(-1, 1)
    slope = cv2.filter2D(displacement.astype(np.float32), -1, kernel, borderType=cv2.BORDER_REPLICATE)
    return cv2.blur(slope, (9, 9))


def movement(first, second):
    """Movement along depth between two grey images, in pixels."""
    flow = cv2.calcOpticalFlowFarneback(first, second, None, pyr_scale=0.5, levels=3, winsize=21,
                                        iterations=5, poly_n=7, poly_sigma=1.5, flags=0)
    return flow[..., 1]


class StiffnessMap:
    """Collects strain over time. `update` returns the map, or None if it is too early."""

    def __init__(self, gap=5):
        self.gap = gap          # frames between the two images that are compared
        self.recent = []
        self.map = None

    def update(self, grey):  # one grey image of the region, 8 bits
        self.recent.append(grey)
        if len(self.recent) <= self.gap:
            return None
        strain = np.abs(axial_strain(movement(self.recent.pop(0), grey)))
        typical = float(np.median(strain))
        if typical >= MIN_STRAIN:
            # 1 means an ordinary area, 0 means an area that was not deformed at all.
            relative = np.clip(strain / typical, 0, 2)
            self.map = relative if self.map is None else MEMORY * self.map + (1 - MEMORY) * relative
        return self.map


def draw(frame, roi, relative):
    """Colour the region of interest: red is stiff, blue is soft."""
    x, y, w, h = roi
    stiff = (255 * (1 - np.clip(relative, 0, 2) / 2)).astype(np.uint8)
    colour = cv2.applyColorMap(stiff, cv2.COLORMAP_JET)
    area = frame[y + EDGE:y + h - EDGE, x + EDGE:x + w - EDGE]
    area[:] = cv2.addWeighted(area, 0.6, colour[EDGE:-EDGE, EDGE:-EDGE], 0.4, 0)
    cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (255, 255, 255), 1)
    return frame


def process(source, target, roi=None, gap=5):
    """Process a video file. Returns the number of frames and the last map."""
    video = cv2.VideoCapture(str(source))
    if not video.isOpened():
        raise ValueError(f"cannot open the video: {source}")
    width, height = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x, y, w, h = roi or (0, 0, width, height)
    if x < 0 or y < 0 or min(w, h) < 4 * EDGE or x + w > width or y + h > height:
        raise ValueError(f"the region must be inside {width} x {height} and at least {4 * EDGE} pixels wide and high")
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), video.get(cv2.CAP_PROP_FPS) or 25, (width, height))
    if not writer.isOpened():
        raise ValueError(f"cannot write the video: {target}")
    state, count, relative = StiffnessMap(gap), 0, None
    while True:
        ok, frame = video.read()
        if not ok:
            break
        relative = state.update(cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY))
        writer.write(frame if relative is None else draw(frame, (x, y, w, h), relative))
        count += 1
    video.release()
    writer.release()
    return count, relative


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="region of interest in pixels, the whole frame by default")
    parser.add_argument("--gap", type=int, default=5, help="frames between the compared images")
    options = parser.parse_args()
    if options.gap < 1:
        parser.error("--gap must be 1 or more")
    try:
        count, relative = process(options.input, options.output, options.roi, options.gap)
    except ValueError as problem:
        parser.error(str(problem))
    print(f"{count} frames processed")
    if relative is None:
        print("The tissue moved too little, so no map was drawn. Try a larger --gap.")


if __name__ == "__main__":
    main()
