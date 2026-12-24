"""Hair and clothes check on drawn people: .venv/bin/python tests/person_test.py"""
import os, re
import cv2
import numpy as np

# tracker.py starts the camera when imported, so take only the functions under test
source = open(os.path.join(os.path.dirname(__file__), "../vision/tracker.py")).read()
exec(re.search(r"HAIR, FACE, CLOTHES.*?(?=\n\n\ndef objects\()", source, re.S)[0])


def person(hair, top, long=False, light=(1, 1, 1), second=None):
    """Colours are blue, green, red. Returns the picture and the mask the model would give."""
    im, mask = np.full((256, 256, 3), 200, "u1"), np.zeros((256, 256), "u1")

    def draw(what, colour, shape):
        for target, value in ((im, colour), (mask, what)):
            shape(target, value)
    draw(CLOTHES, top, lambda t, v: cv2.rectangle(t, (50, 170), (206, 255), v, -1))
    if second:
        draw(CLOTHES, second, lambda t, v: cv2.rectangle(t, (50, 210), (206, 255), v, -1))
    if hair:
        draw(HAIR, hair, lambda t, v: cv2.ellipse(t, (128, 90), (52, 62), 0, 0, 360, v, -1))
        if long:
            draw(HAIR, hair, lambda t, v: cv2.rectangle(t, (76, 90), (180, 200), v, -1))
    draw(FACE, (130, 160, 210), lambda t, v: cv2.ellipse(t, (128, 105), (38, 50), 0, 0, 360, v, -1))
    return looks(np.clip(im * np.array(light), 0, 255).astype("u1"), mask)


dark, blond = (30, 32, 38), (110, 165, 205)
lights = {"day": (1, 1, 1), "dim": (0.45, 0.45, 0.45), "warm lamp": (0.55, 0.8, 1.05)}
for name, light in lights.items():
    assert person(dark, (40, 40, 190), light=light) == {"hair": "short dark hair", "top": "red top"}, name
    assert person(blond, (170, 60, 40), long=True, light=light)["hair"] == "long blond hair", name
assert person(None, (30, 30, 30)) == {"hair": "very short or no visible hair", "top": "black top"}
assert person(dark, (235, 235, 235), second=(170, 60, 40))["top"] in ("white and blue top", "blue and white top")
assert looks(np.zeros((256, 256, 3), "u1"), np.zeros((256, 256), "u1")) == {}, "nobody there"
print("ok")
