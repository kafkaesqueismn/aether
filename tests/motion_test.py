"""Phantom motion check: .venv/bin/python tests/motion_test.py"""
import os, re
import cv2
import numpy as np

# tracker.py starts the camera when imported, so take only the function under test
source = open(os.path.join(os.path.dirname(__file__), "../vision/tracker.py")).read()
exec(re.search(r"def motion_cells.*?(?=\n\n\ndef motion\()", source, re.S)[0])

rng = np.random.default_rng(1)
flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
texture = cv2.GaussianBlur(rng.integers(0, 255, (90, 90), "u1"), (0, 0), 2)
texture = cv2.normalize(texture, None, 20, 235, cv2.NORM_MINMAX)


def scene(x, light, noise):
    """A plain wall with a textured square on it."""
    im = np.full((180, 320), 90.0)
    im[45:135, x:x + 90] = texture
    im = im * light + cv2.resize(rng.normal(0, noise, (90, 160)), (320, 180))
    return np.clip(im, 0, 255).astype("u1")


# the least motion that must survive; in the last, grainiest picture showing nothing is acceptable
for light, noise, least in ((1, 4, 4), (0.3, 3, 3.5), (0.3, 5, 1.5), (0.3, 10, 0)):
    still = np.array([motion_cells(flow, scene(100, light, noise), scene(100, light, noise)) for _ in range(20)])
    ghosts = (np.linalg.norm(still, axis=-1) > 0.5).mean()
    moved = np.array([motion_cells(flow, scene(100, light, noise), scene(105, light, noise)) for _ in range(20)])
    inside = moved[:, 6:12, 12:17, 0].mean()
    wall = (np.linalg.norm(moved[:, :, 25:], axis=-1) > 0.5).mean()
    print(f"light {light} noise {noise}: ghosts {ghosts:.1%}, wall {wall:.1%}, true 5 px measured {inside:.1f}")
    assert ghosts < 0.01 and wall < 0.01, "motion where nothing moves"
    assert inside > least, "real motion was lost"
