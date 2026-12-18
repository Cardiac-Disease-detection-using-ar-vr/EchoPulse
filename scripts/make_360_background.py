"""
Generate a 360-degree (equirectangular) clinical-environment background for
the VR scene (src/vr/env/clinical_360.jpg).

No free, properly-licensed real clinical/hospital 360 photo turned up (web
search returned only paid stock-photo listings), and this project already
has one unresolved asset-license question (heart.glb) -- not worth adding a
second one from a scraped stock image. So this is a self-generated,
stylised equirectangular panorama instead: a soft clinical blue/white room
with a visible floor/ceiling seam and simple monitor-shaped panels on the
walls, drawn procedurally (no copyrighted or scraped material). It is
explicitly illustrative, same as the rest of this project's visual
placeholders -- not a real hospital photo.

Usage:
    python scripts/make_360_background.py [out_path] [width]
"""
import math
import random
import sys

from PIL import Image, ImageDraw, ImageFilter


def make_panorama(width=2048, out_path="src/vr/env/clinical_360.jpg"):
    height = width // 2
    img = Image.new("RGB", (width, height), (10, 16, 32))
    draw = ImageDraw.Draw(img)

    # Vertical gradient: dark ceiling -> soft clinical blue walls -> dark floor,
    # with the horizon (eye level) placed at image middle, as equirectangular
    # projections expect.
    for y in range(height):
        t = y / height  # 0 at top (ceiling) .. 1 at bottom (floor)
        if t < 0.42:
            # ceiling: dark navy fading down to wall colour
            k = t / 0.42
            r, g, b = (8 + 10 * k, 12 + 18 * k, 26 + 34 * k)
        elif t < 0.58:
            # wall band: soft clinical blue-white
            k = (t - 0.42) / 0.16
            r, g, b = (18 + 40 * k, 30 + 55 * k, 60 + 70 * k)
        else:
            # floor: cooler, darker, slight reflection gradient
            k = (t - 0.58) / 0.42
            r, g, b = (16 - 6 * k, 24 - 8 * k, 48 - 14 * k)
        draw.line([(0, y), (width, y)], fill=(int(r), int(g), int(b)))

    # Wall-mounted "monitor" panels (abstract, no real UI copied) spaced
    # around the full 360 degrees, each a soft glowing rectangle with a
    # scanline pattern, suggesting a clinical monitoring bay.
    random.seed(7)
    wall_y0, wall_y1 = int(height * 0.40), int(height * 0.60)
    n_panels = 10
    for i in range(n_panels):
        cx = int((i + 0.5) / n_panels * width)
        pw, ph = int(width * 0.045), int((wall_y1 - wall_y0) * 0.6)
        cy = (wall_y0 + wall_y1) // 2
        x0, x1 = cx - pw // 2, cx + pw // 2
        y0, y1 = cy - ph // 2, cy + ph // 2
        glow = (60, 170, 210) if i % 3 else (190, 90, 190)
        draw.rounded_rectangle([x0, y0, x1, y1], radius=6, outline=glow, width=3,
                                fill=(14, 22, 40))
        for sy in range(y0 + 6, y1 - 6, 5):
            draw.line([(x0 + 4, sy), (x1 - 4, sy)], fill=tuple(c // 2 for c in glow), width=1)

    # Soft floor grid lines (reinforces the A-Frame scene's own grid floor
    # when seen through it, without fighting it).
    for gx in range(0, width, max(1, width // 24)):
        draw.line([(gx, wall_y1), (gx, height)], fill=(26, 60, 90), width=1)

    # A couple of soft neon accent glows near the top corners, echoing the
    # scene's own cyan/magenta corner lights so the background doesn't clash.
    glow_layer = Image.new("RGB", (width, height), (0, 0, 0))
    gdraw = ImageDraw.Draw(glow_layer)
    for cx, cy, colour, r in [
        (int(width * 0.08), int(height * 0.12), (60, 220, 255), width * 0.1),
        (int(width * 0.92), int(height * 0.12), (255, 95, 208), width * 0.1),
    ]:
        gdraw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=colour)
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=width * 0.03))
    img = Image.blend(img, Image.blend(img, glow_layer, 1.0), 0.0)
    img = Image.composite(Image.blend(img, glow_layer, 0.5), img,
                           Image.eval(glow_layer.convert("L"), lambda p: min(255, p * 2)))

    img.save(out_path, quality=90)
    print(f"Saved {width}x{height} equirectangular background to {out_path}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "src/vr/env/clinical_360.jpg"
    width = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    make_panorama(width, out)
