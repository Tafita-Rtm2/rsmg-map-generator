"""Apercu de la carte : belle image + destination. Photo personnelle : assets/preview/RN7.jpg (sinon rendu Blender)."""
import os
from PIL import Image, ImageDraw, ImageFont

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
DEST = {"RN1": "Tsiroanomandidy", "RN2": "Toamasina", "RN4": "Mahajanga", "RN6": "Antsiranana", "RN7": "Toliara"}
DEPART = {"RN6": "Ambondromamy"}


def font(size, bold=True):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""), size)
    except OSError:
        return ImageFont.load_default(size)


def fit(d, text, size, width, bold=True):
    f = font(size, bold)
    while size > 14 and d.textlength(text, font=f) > width:
        size -= 2
        f = font(size, bold)
    return f


def make(path, road, km0, km1, stops):
    """stops : noms des arrets dans l'ordre. km0, km1 : tronçon de la carte."""
    road = str(road).upper()
    src = os.path.join(ASSETS, "preview", road + ".jpg")
    if not os.path.isfile(src):
        src = os.path.join(ASSETS, "preview_bg.jpg")
    im = Image.open(src).convert("RGB")
    s = min(im.size)
    im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)).resize((768, 768), Image.LANCZOS)
    shade = Image.new("L", (1, 768), 0)                      # voiles sombres en haut et en bas pour lire le texte
    for y in range(768):
        shade.putpixel((0, y), int(max(0, 150 * (1 - y / 190), 225 * (y - 500) / 190) if y < 690 else 225))
    im = Image.composite(Image.new("RGB", im.size, (6, 12, 24)), im, shade.resize(im.size))
    d = ImageDraw.Draw(im)
    f = font(40)
    w = d.textlength(road, font=f)
    d.rounded_rectangle([28, 28, 28 + w + 40, 92], 10, fill=(200, 30, 40), outline=(255, 255, 255), width=3)
    d.text((48, 36), road, font=f, fill="white")
    title = f"{DEPART.get(road, 'Antananarivo')} → {DEST[road]}" if road in DEST else f"Route nationale {road[2:]}"
    d.text((32, 612), title, font=fit(d, title, 58, 704), fill="white")
    names = [n for n in stops if n]
    line = f"{names[0]} → {names[-1]}" if len(names) > 1 else "Madagascar"
    d.text((32, 686), line, font=fit(d, line, 30, 704, False), fill=(255, 214, 140))
    d.text((32, 726), f"km {km0:g} à {km1:g}", font=font(24, False), fill=(200, 214, 230))
    im.save(path, optimize=True)
