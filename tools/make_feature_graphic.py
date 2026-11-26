"""Draw the Play Store feature graphic (1024 x 500): the launcher mark on the
brand green with the name and tagline.

    python tools/make_feature_graphic.py app
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

from make_icon import GREEN, WHITE, foreground

W, H = 1024, 500
K = 2  # supersample


def font(size, bold):
    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else \
        ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        for d in ("", "C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu"):
            try:
                return ImageFont.truetype(os.path.join(d, n) if d else n, size)
            except OSError:
                pass
    return ImageFont.load_default(size)


def main(app):
    im = Image.new("RGBA", (W * K, H * K), GREEN)
    d = ImageDraw.Draw(im)
    # soft lighter band behind the mark
    d.ellipse([-260 * K, -120 * K, 520 * K, 640 * K], fill=(0x3A, 0x8C, 0x5D, 255))

    mark = foreground(WHITE, GREEN, WHITE).resize((440 * K, 440 * K), Image.LANCZOS)
    im.alpha_composite(mark, (30 * K, 30 * K))

    x = 470 * K
    d.text((x, 150 * K), "CropShield", font=font(96 * K, True), fill=WHITE)
    tag = font(38 * K, False)
    d.text((x, 275 * K), "Check crop leaves for disease.", font=tag, fill=WHITE)
    d.text((x, 325 * K), "Works offline.", font=tag, fill=(0xDC, 0xEB, 0xDD, 255))

    out = os.path.join(app, "store", "feature_graphic.png")
    im.convert("RGB").resize((W, H), Image.LANCZOS).save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    main(sys.argv[1])
