"""Apercu de la carte : photo RSMG + nom de la route, villes et message. Photo personnelle : assets/preview/RN7.jpg (sinon rendu Blender)."""
import os
from PIL import Image, ImageDraw, ImageFont

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
DEST = {"RN1": "Tsiroanomandidy", "RN2": "Toamasina", "RN4": "Mahajanga", "RN6": "Antsiranana", "RN7": "Toliara"}
DEPART = {"RN6": "Ambondromamy"}
LONGUEUR = {"RN1": 250}
VIA = {"RN1": "Imerintsiatosika · Arivonimamo · Miarinarivo · Analavory",
       "RN2": "Manjakandriana · Moramanga · Brickaville",
       "RN4": "Ankazobe · Maevatanana · Ambondromamy",
       "RN6": "Antsohihy · Ambanja · Ambilobe",
       "RN7": "Ambatolampy · Antsirabe · Ambositra · Fianarantsoa"}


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
    top = max(0, min(im.height - s, (im.height - s) * 45 // 100))           # photo en hauteur : le vehicule reste visible
    im = im.crop(((im.width - s) // 2, top, (im.width + s) // 2, top + s)).resize((768, 768), Image.LANCZOS)
    shade = Image.new("L", (1, 768), 0)                      # voiles sombres en haut et en bas pour lire le texte
    for y in range(768):
        shade.putpixel((0, y), int(max(0, 175 * (1 - y / 200), min(232, 232 * (y - 468) / 150))))
    im = Image.composite(Image.new("RGB", im.size, (6, 12, 24)), im, shade.resize(im.size))
    d = ImageDraw.Draw(im)
    num = road[2:]
    f = font(52)
    w = d.textlength(road, font=f)
    d.rounded_rectangle([28, 26, 28 + w + 40, 104], 12, fill=(200, 30, 40), outline=(255, 255, 255), width=4)
    d.text((48, 34), road, font=f, fill="white")
    x = 28 + w + 62
    big = f"Route Nationale {num}" if road.startswith("RN") else road
    d.text((x, 36), big, font=fit(d, big, 34, 768 - x - 24), fill="white", stroke_width=2, stroke_fill=(6, 12, 24))
    d.text((x, 76), "Madagascar · RSMG", font=font(22, False), fill=(255, 214, 140), stroke_width=2, stroke_fill=(6, 12, 24))

    def center(y, text, size, color, bold=True):
        f_ = fit(d, text, size, 712, bold)
        d.text(((768 - d.textlength(text, font=f_)) / 2, y), text, font=f_, fill=color)

    center(560, f"{DEPART.get(road, 'Antananarivo')} → {DEST[road]}" if road in DEST else big, 54, "white")
    if road in VIA:
        center(630, "via " + VIA[road], 26, (255, 214, 140), False)
    total = LONGUEUR.get(road)                                # longueur de la route entiere, pas du troncon genere
    center(668, f"{total} km" if total else f"km {km0:g} à {km1:g}", 30, (200, 214, 230))
    d.line([(214, 708), (554, 708)], fill=(200, 30, 40), width=3)
    center(718, f"Bienvenue sur la {road} — Bonne route !", 28, "white")
    im.save(path, optimize=True)
