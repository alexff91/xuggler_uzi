# xuggler_uzi

A small program that shows stiff areas in an ultrasound video recorded while the tissue is pressed.

![Left: a synthetic frame. Right: the map, red is stiff. The white circle is the true stiff area.](demo.png)

The picture is made from synthetic frames. Left: a frame. Right: the map, where red is stiff and blue is soft. The white circle is the true position of the stiff area, and the black line is what the program found.

This is research code, not a medical tool. It must not be used for diagnosis.

## History

The repository was created in 2012 for post-processing of video frames with the Java library Xuggler, but it held only a description. The first working program is in [sonarspring](https://github.com/alexff91/sonarspring) (Java and Scala, 2012 to 2014). It compared the brightness of the last 30 frames, matched SURF points between frames and grouped the points into areas.

The program here was written in 2026 in Python. It keeps the three ideas, many frames, tracking and grouping, but applies them to deformation instead of brightness.

## Use

```
pip install -r requirements.txt
python stiffness.py input.mp4 output.mp4 --roi 40 60 200 160
```

`--roi` is the region of interest: x, y, width and height in pixels. Choose only the ultrasound image, without text and scales. If the tissue moves slowly, use a larger `--gap`.

To make the synthetic video and the picture above:

```
python demo.py
```

## How it works

1. Dense optical flow gives the movement of the tissue between two frames.
2. The slope of the movement along depth is the strain: how much each area is deformed.
3. Many pairs of frames are combined by least squares. Pressing and releasing give strain of opposite sign, so random errors cancel out, and strong presses count more than weak ones.
4. The result is relative to ordinary tissue. The largest area with less than 70% of the typical strain is outlined.

## Limits

- Tested on synthetic video only, not on recordings from a scanner.
- The synthetic stiff area is four times stiffer than the tissue around it. Smaller differences were not tested.
- The program always outlines the largest stiff area, even if it is only noise.
- The map is relative. It does not give stiffness in kilopascals.
- A border of 16 pixels is not coloured, because strain is not reliable there.
- Moving the probe sideways or out of the plane gives wrong maps.

## Tests

```
python -m pytest
```
