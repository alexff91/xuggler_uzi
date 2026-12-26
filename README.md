# xuggler_uzi

A small program that shows stiff areas in an ultrasound video recorded while the tissue is pressed.

![Left: a synthetic frame. Right: the map, red is stiff. The white circle is the true stiff area.](demo.png)

The picture is made from synthetic frames. Left: a frame. Right: the map, where red is stiff and blue is soft. The white circle is the true position of the stiff area.

This is research code, not a medical tool. It must not be used for diagnosis.

## History

The repository was created in 2012 for post-processing of video frames with the Java library Xuggler, but it held only a description. The program here was written in 2026 in Python. It follows the tissue from frame to frame instead of comparing brightness.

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
3. Strain is divided by its median in the region. Areas with a low value are stiffer than the rest.
4. Maps are averaged over time. Frame pairs with too little pressing are skipped.

## Limits

- Tested on synthetic video only, not on recordings from a scanner.
- The map is relative. It does not give stiffness in kilopascals.
- A border of 16 pixels is not coloured, because strain is not reliable there.
- Moving the probe sideways or out of the plane gives wrong maps.

## Tests

```
python -m pytest
```
