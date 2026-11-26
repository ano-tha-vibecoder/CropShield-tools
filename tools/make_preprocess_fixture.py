"""Write the fixed-image fixture for the Dart preprocessing unit test (spec section 8).

    python tools/make_preprocess_fixture.py

Creates app/test/fixtures/:
  preprocess_input.png          300x220 RGB, deterministic
  preprocess_gallery.f32        expected output, gallery path (squash), float32 LE, 128*128*3
  preprocess_camera.f32         expected output, camera path (0.8 centred square)
PNG is lossless, so the Dart and Python decoders see identical pixels and
the outputs must agree to 3 decimal places.
"""

import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cropshield_common as cc  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "test", "fixtures")


def main():
    os.makedirs(OUT, exist_ok=True)
    h, w = 220, 300
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(42)
    img = np.stack([
        (xx * 255 / (w - 1)),
        (yy * 255 / (h - 1)),
        127 + 100 * np.sin(xx / 7.0) * np.cos(yy / 5.0),
    ], axis=-1) + rng.normal(0, 12, (h, w, 3))
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    Image.fromarray(img, "RGB").save(os.path.join(OUT, "preprocess_input.png"))

    gallery = cc.reference_preprocess(img)
    camera = cc.reference_preprocess(img, 0.8)
    assert gallery.shape == (128, 128, 3) and camera.shape == (128, 128, 3)
    gallery.astype("<f4").tofile(os.path.join(OUT, "preprocess_gallery.f32"))
    camera.astype("<f4").tofile(os.path.join(OUT, "preprocess_camera.f32"))
    print("fixture written to", os.path.normpath(OUT))
    print("gallery[0,0] =", gallery[0, 0], " camera[64,64] =", camera[64, 64])


if __name__ == "__main__":
    main()
