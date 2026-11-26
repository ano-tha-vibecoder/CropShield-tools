"""Draw the CropShield launcher icon (white shield + green leaf on brand green).

    python tools/make_icon.py app

Writes the legacy, adaptive and monochrome mipmaps and app/store/icon_512.png.
"""
import math
import os
import sys

from PIL import Image, ImageDraw

GREEN = (0x2F, 0x7D, 0x4F, 255)
WHITE = (255, 255, 255, 255)
S = 2048  # supersampled canvas = 108dp adaptive layer


def shield(d, cx, cy, w, h, fill):
    top = cy - h / 2
    pts = [(cx - w / 2, top + h * 0.12), (cx, top), (cx + w / 2, top + h * 0.12)]
    # right side down to the point along a curve
    for i in range(1, 31):
        t = i / 30
        x = cx + w / 2 * (1 - t ** 2.2)
        y = top + h * 0.12 + (h * 0.88) * (0.55 * t + 0.45 * math.sin(t * math.pi / 2))
        pts.append((x, y))
    left = [(2 * cx - x, y) for x, y in reversed(pts[3:])]
    d.polygon(pts + left, fill=fill)


def leaf(d, cx, cy, length, width, angle, fill, vein):
    pts = []
    for i in range(61):
        t = i / 60
        x = (t - 0.5) * length
        y = math.sin(t * math.pi) ** 0.9 * width / 2
        pts.append((x, y))
    pts += [(x, -y) for x, y in reversed(pts)]
    a = math.radians(angle)
    rot = lambda p: (cx + p[0] * math.cos(a) - p[1] * math.sin(a), cy + p[0] * math.sin(a) + p[1] * math.cos(a))
    d.polygon([rot(p) for p in pts], fill=fill)
    d.line([rot((-length * 0.56, 0)), rot((length * 0.36, 0))], fill=vein, width=int(width * 0.07))
    for k in (-0.26, -0.06, 0.14):
        for sgn in (1, -1):
            d.line([rot((k * length, 0)), rot(((k + 0.11) * length, sgn * width * 0.26))],
                   fill=vein, width=int(width * 0.045))


def foreground(color_shield, color_leaf, vein, bg=(0, 0, 0, 0)):
    im = Image.new("RGBA", (S, S), bg)
    d = ImageDraw.Draw(im)
    # adaptive safe zone is the central 66/108; keep the mark inside ~58%.
    shield(d, S / 2, S / 2 + S * 0.01, S * 0.46, S * 0.56, color_shield)
    leaf(d, S / 2, S / 2 - S * 0.005, S * 0.36, S * 0.17, -50, color_leaf, vein)
    return im


def save(im, path, px):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.resize((px, px), Image.LANCZOS).save(path, optimize=True)


def main(app):
    res = os.path.join(app, "android", "app", "src", "main", "res")
    dens = {"mdpi": 1, "hdpi": 1.5, "xhdpi": 2, "xxhdpi": 3, "xxxhdpi": 4}
    fg = foreground(WHITE, GREEN, WHITE)
    mono = foreground(WHITE, (0, 0, 0, 0), (0, 0, 0, 0))  # silhouette; launcher tints it

    # legacy icon: rounded square of the full layer (pre-API 26 launchers)
    full = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=S * 0.22, fill=255)
    bgsq = Image.new("RGBA", (S, S), GREEN)
    full.paste(bgsq, (0, 0), mask)
    full.alpha_composite(fg.resize((S, S)))
    legacy = full.crop((int(S * 0.0), int(S * 0.0), S, S))

    for name, k in dens.items():
        save(legacy, os.path.join(res, f"mipmap-{name}", "ic_launcher.png"), int(48 * k))
        save(fg, os.path.join(res, f"mipmap-{name}", "ic_launcher_foreground.png"), int(108 * k))
        save(mono, os.path.join(res, f"mipmap-{name}", "ic_launcher_monochrome.png"), int(108 * k))

    # Play Store listing icon: 512x512, full-bleed square (Play applies the mask).
    store = Image.new("RGBA", (S, S), GREEN)
    store.alpha_composite(fg)
    os.makedirs(os.path.join(app, "store"), exist_ok=True)
    store.convert("RGB").resize((512, 512), Image.LANCZOS).save(os.path.join(app, "store", "icon_512.png"))
    print("done")


if __name__ == "__main__":
    main(sys.argv[1])
