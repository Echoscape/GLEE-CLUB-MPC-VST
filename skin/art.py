#!/usr/bin/env python3
"""art.py - draws Glee Club's rubber-hose cartoon skin into ../assets/ (ECHOSCAPE).

Built from the user's own cartoon artwork in skin/src/ (guitar, microphone, note characters, the cream knob face
with the carrot nose, the asset sheet), keyed out of their dark backgrounds, plus code-drawn panels and lettering.

    knob_face.png     64-frame knob strip: the face stays upright, the carrot nose swings from min to max
    note_in.png       13 frames, the note being played (C .. B, then a resting frame)
    note_harm.png     13 frames, the harmony note
    singers.png       7 frames, the choir on stage: 0 .. 6 singing note characters
    bg_*.png          page backgrounds (1280 x 628) lined up with the ui.json slot grid
    browser_images/   270 x 110 Sounds-mode tile and 64 x 64 track-edit icon
Run:  python3 skin/art.py
"""
import math
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
SRC = os.path.join(HERE, "src")
ASSETS = os.path.join(PROJECT, "assets")
GF = "/usr/share/fonts/truetype/google-fonts/ofl"
SDKF = os.path.join(PROJECT, "..", "..", "tools", "fonts")

W, H = 1280, 628
SX = [23, 343, 663, 983]
SY = [45, 196, 346, 497]
SW, SH = 278, 107

BG = (31, 29, 28)
INK = (24, 20, 18)
CREAM = (240, 226, 190)
CREAM2 = (214, 196, 150)
RED = (205, 62, 52)
BLUE = (110, 140, 156)
MUSTARD = (226, 172, 64)


def font(name, size):
    paths = {"title": os.path.join(GF, "archivoblack", "ArchivoBlack-Regular.ttf"),
             "comic": os.path.join(GF, "comicrelief", "ComicRelief-Bold.ttf"),
             "ui": os.path.join(SDKF, "TitilliumWeb-Bold.ttf")}
    return ImageFont.truetype(paths[name], size)


# ------------------------------------------------------------------------------------------ cutouts
def cutout(name, tol=18):
    """The user's picture with its dark background keyed out (flood from the border), cropped to the art."""
    im = cv2.imread(os.path.join(SRC, name))
    edge = np.concatenate([im[:8].reshape(-1, 3), im[-8:].reshape(-1, 3), im[:, :8].reshape(-1, 3), im[:, -8:].reshape(-1, 3)])
    bg = np.median(edge, axis=0)
    near = (np.abs(im.astype(int) - bg).max(axis=2) < tol).astype(np.uint8)
    n, lab = cv2.connectedComponents(near, connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    alpha = (~np.isin(lab, list(border))).astype(np.uint8) * 255
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n2, lab2, st, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), 8)
    keep = np.zeros_like(alpha)
    for k in range(1, n2):
        if st[k, cv2.CC_STAT_AREA] > 60:
            keep[lab2 == k] = 255
    keep = cv2.GaussianBlur(keep, (3, 3), 0)
    rgba = cv2.cvtColor(im, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = keep
    ys, xs = np.where(keep > 0)
    return Image.fromarray(rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


def fit(img, w=None, h=None):
    s = min((w or 1e9) / img.width, (h or 1e9) / img.height)
    return img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)


def shadowed(base, img, x, y, off=(6, 7)):
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sh.putalpha(img.getchannel("A").point(lambda a: a * 0.55))
    base.alpha_composite(sh.filter(ImageFilter.GaussianBlur(4)), (int(x + off[0]), int(y + off[1])))
    base.alpha_composite(img, (int(x), int(y)))


# ------------------------------------------------------------------------------------------ knob
def knob_strip(size=100, frames=64):
    im = cv2.imread(os.path.join(SRC, "b508f8f4.jpg"))
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    orange = ((hsv[..., 0] >= 4) & (hsv[..., 0] <= 22) & (hsv[..., 1] > 110) & (hsv[..., 2] > 120)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(orange, 8)
    carrot = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    region = cv2.dilate(carrot, np.ones((21, 21), np.uint8))
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    nose = ((carrot > 0) | ((region > 0) & (gray < 110))).astype(np.uint8) * 255
    nose = cv2.morphologyEx(nose, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # the face without its nose: paint the nose area with the face's cream
    face = cv2.inpaint(im, cv2.dilate(nose, np.ones((17, 17), np.uint8)), 13, cv2.INPAINT_TELEA)
    cx, cy, r = 511, 513, 268                      # face circle incl. its ink outline
    pivot = (500, 492)                             # where the carrot leaves the face
    base_dir = math.degrees(math.atan2(633 - 492, 690 - 500))      # carrot direction (clockwise from +x)
    rgba_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGBA)
    rgba_nose = cv2.cvtColor(im, cv2.COLOR_BGR2RGBA)
    rgba_nose[:, :, 3] = cv2.GaussianBlur(nose, (3, 3), 0)
    yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]]
    circ = (((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r).astype(np.uint8) * 255
    rgba_face[:, :, 3] = cv2.GaussianBlur(circ, (5, 5), 0)
    face_img = Image.fromarray(rgba_face).crop((cx - r, cy - r, cx + r, cy + r))
    nose_img = Image.fromarray(rgba_nose).crop((cx - r, cy - r, cx + r, cy + r))
    pv = (pivot[0] - (cx - r), pivot[1] - (cy - r))
    # a dark nostril where the nose is pinned
    d = ImageDraw.Draw(face_img)
    d.ellipse((pv[0] - 22, pv[1] - 22, pv[0] + 22, pv[1] + 22), fill=(205, 108, 52, 255), outline=INK + (255,), width=9)
    strip = Image.new("RGBA", (size, size * frames), (0, 0, 0, 0))
    for f in range(frames):
        v = f / (frames - 1)
        target = 135 + 270 * v                    # screen angle (clockwise from +x): 135 = 7:30 o'clock ... 405 = 4:30
        rot = target - base_dir
        frame = face_img.copy()
        n2 = nose_img.rotate(-rot, resample=Image.BICUBIC, center=pv)
        frame.alpha_composite(n2)
        strip.alpha_composite(frame.resize((size, size), Image.LANCZOS), (0, f * size))
    return strip


# ------------------------------------------------------------------------------------------ lettering
def outlined_text(img, xy, text, f, fill, outline=INK, stroke=6, shadow=RED, anchor="lm", shadow_off=(5, 5)):
    d = ImageDraw.Draw(img)
    if shadow:
        d.text((xy[0] + shadow_off[0], xy[1] + shadow_off[1]), text, font=f, fill=shadow + (255,), anchor=anchor,
               stroke_width=stroke, stroke_fill=outline + (255,))
    d.text(xy, text, font=f, fill=fill + (255,), anchor=anchor, stroke_width=stroke, stroke_fill=outline + (255,))


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_strip(fill, w=150, h=170):
    """13 frames: a cream speech-bubble card with the note name; frame 12 is the resting card."""
    strip = Image.new("RGBA", (w, h * 13), (0, 0, 0, 0))
    for i in range(13):
        fr = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(fr)
        d.rounded_rectangle((14, 14, w * 2 - 6, h * 2 - 6), 44, fill=(10, 8, 8, 160))
        d.rounded_rectangle((6, 6, w * 2 - 16, h * 2 - 16), 44, fill=CREAM + (255,), outline=INK + (255,), width=10)
        for k in range(40):                         # halftone shade along the bottom
            pass
        if i < 12:
            name = NOTE_NAMES[i]
            f = font("title", 170 if len(name) == 1 else 128)
            outlined_text(fr, (w - 5, h - 10), name, f, fill, stroke=9, shadow=INK, anchor="mm", shadow_off=(7, 7))
        else:
            f = font("comic", 64)
            d.text((w - 5, h - 34), "zzz", font=f, fill=CREAM2 + (255,), anchor="mm", stroke_width=6, stroke_fill=INK + (255,))
            d.text((w - 5, h + 52), "play!", font=font("comic", 46), fill=(150, 130, 100, 255), anchor="mm")
        strip.alpha_composite(fr.resize((w, h), Image.LANCZOS), (0, i * h))
    return strip


def singers_strip(red_note, blue_note, w=440, h=230):
    """7 frames: the choir stage with 0 .. 6 singing note characters on risers."""
    rnd = random.Random(4)
    spots = [(0.50, 0.62), (0.28, 0.62), (0.72, 0.62), (0.38, 0.30), (0.62, 0.30), (0.12, 0.40)]
    strip = Image.new("RGBA", (w, h * 7), (0, 0, 0, 0))
    reds = fit(red_note, h=118)
    blues = fit(blue_note, h=96)
    for n in range(7):
        fr = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(fr)
        # risers
        d.rounded_rectangle((20, h - 40, w - 20, h - 6), 10, fill=(92, 46, 38, 255), outline=INK + (255,), width=4)
        d.rounded_rectangle((70, h - 72, w - 70, h - 40), 10, fill=(120, 60, 48, 255), outline=INK + (255,), width=4)
        if n == 0:
            d.text((w // 2, h // 2 - 18), "shh... the choir", font=font("comic", 30), fill=(150, 130, 100, 255), anchor="mm")
            d.text((w // 2, h // 2 + 16), "is waiting", font=font("comic", 30), fill=(150, 130, 100, 255), anchor="mm")
        order = sorted(range(n), key=lambda k: spots[k][1])       # back row first
        for k in order:
            sx, sy = spots[k]
            ch = reds if k % 2 == 0 else blues
            if k in (3, 4, 5):
                ch = fit(ch, h=int(ch.height * 0.86))
            x = int(sx * w - ch.width / 2)
            y = int(sy * h - ch.height / 2) - (6 if k < 3 else 22)
            shadowed(fr, ch, x, y, off=(4, 5))
        if n:                                        # little sung notes floating up
            for k in range(n + 1):
                x, y = rnd.uniform(30, w - 30), rnd.uniform(10, 60)
                d.text((x, y), rnd.choice(["\u266a", "\u266b"]), font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30),
                       fill=rnd.choice([CREAM, MUSTARD, (230, 120, 110)]) + (255,), anchor="mm", stroke_width=2, stroke_fill=INK + (255,))
        strip.alpha_composite(fr, (0, n * h))
    return strip


# ------------------------------------------------------------------------------------------ pages
def texture():
    rnd = random.Random(11)
    im = Image.new("RGBA", (W, H), BG + (255,))
    d = ImageDraw.Draw(im)
    for y in range(0, H, 9):                         # halftone dots, fading towards the centre
        for x in range((y // 9) % 2 * 4, W, 9):
            u, v = (x - W / 2) / W, (y - H / 2) / H
            r = 0.4 + 1.6 * (u * u + v * v) * 2.2
            if r > 0.6:
                d.ellipse((x - r, y - r, x + r, y + r), fill=(44, 41, 38, 255))
    for _ in range(1400):                            # paper grain
        x, y = rnd.uniform(0, W), rnd.uniform(0, H)
        c = rnd.choice([(40, 37, 35), (26, 24, 23)])
        d.point((x, y), fill=c + (255,))
    return im


def title(im, sub):
    outlined_text(im, (SX[0] + 2, 22), "GLEE CLUB", font("title", 30), CREAM, stroke=3, shadow=RED, shadow_off=(3, 3))
    d = ImageDraw.Draw(im)
    d.text((SX[0] + 214, 24), sub, font=font("ui", 22), fill=CREAM2 + (255,), anchor="lm")
    d.text((W - 24, 24), "by ECHOSCAPE", font=font("ui", 22), fill=(170, 150, 112, 255), anchor="rm")


def slot_cards(im, slots):
    """Soft cream-edged cards under the control slots (col, row)."""
    d = ImageDraw.Draw(im)
    for c, r in slots:
        x, y = SX[c], SY[r]
        d.rounded_rectangle((x - 4, y - 3, x + SW + 4, y + SH + 3), 18, fill=(38, 35, 33, 255), outline=(78, 70, 60, 255), width=2)


def panel(im, x0, y0, x1, y1, fill=(40, 36, 33)):
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((x0 + 6, y0 + 7, x1 + 6, y1 + 7), 26, fill=(12, 10, 10, 255))
    d.rounded_rectangle((x0, y0, x1, y1), 26, fill=fill + (255,), outline=INK + (255,), width=5)
    d.rounded_rectangle((x0 + 7, y0 + 7, x1 - 7, y1 - 7), 21, outline=(84, 74, 62, 255), width=2)


def caption(im, x, y, text, colour=CREAM, size=24, anchor="mm"):
    outlined_text(im, (x, y), text, font("title", size), colour, stroke=3, shadow=None, anchor=anchor)


def wiggles(im, x, y, n=3, colour=CREAM2, flip=False):
    d = ImageDraw.Draw(im)
    for k in range(n):
        a = (k - 1) * 18
        dx, dy = math.cos(math.radians(a)) * (-1 if flip else 1), math.sin(math.radians(a))
        d.line((x + dx * 10, y + dy * 10, x + dx * 26, y + dy * 26), fill=colour + (255,), width=4)


def arrow(im, x, y, w=60):
    d = ImageDraw.Draw(im)
    pts = [(x, y - 9), (x + w - 26, y - 9), (x + w - 26, y - 22), (x + w, y), (x + w - 26, y + 22), (x + w - 26, y + 9), (x, y + 9)]
    d.polygon([(px + 4, py + 5) for px, py in pts], fill=(10, 8, 8, 255))
    d.polygon(pts, fill=MUSTARD + (255,), outline=INK + (255,), width=4)


def main():
    os.makedirs(ASSETS, exist_ok=True)
    guitar = cutout("f2cfc71d.jpg")
    mic = cutout("8aa4ea4a.jpg")
    red_note = cutout("9c396756.jpg")
    blue_note = cutout("7022f141.jpg")

    knob_strip().save(os.path.join(ASSETS, "knob_face.png"))
    note_strip(RED).save(os.path.join(ASSETS, "note_in.png"))
    note_strip((96, 132, 150)).save(os.path.join(ASSETS, "note_harm.png"))
    singers_strip(red_note, blue_note).save(os.path.join(ASSETS, "singers.png"))

    all_slots = [(c, r) for c in range(4) for r in range(2)]

    # ---- STAGE: rows 0-1 controls, rows 2-3 the show (art region x 23..941, y 346..604); Hold + Vowel in column 3
    im = texture()
    title(im, "harmony + choir")
    slot_cards(im, all_slots + [(3, 2), (3, 3)])
    panel(im, SX[0] - 6, SY[2] - 8, SX[2] + SW + 6, SY[3] + SH + 6)
    shadowed(im, fit(guitar, h=236), SX[0] + 4, SY[2] + 6)
    caption(im, 252, SY[2] + 20, "YOU PLAY")
    caption(im, 452, SY[2] + 20, "IT SINGS")
    arrow(im, 322, SY[2] + 130)
    shadowed(im, fit(mic, h=232), 532, SY[2] + 10)
    caption(im, 772, SY[2] + 20, "THE CHOIR")
    im.save(os.path.join(ASSETS, "bg_stage.png"))

    # ---- HARMONY page: rows 0-1 controls, rows 2-3 art
    im = texture()
    title(im, "the harmony voice")
    slot_cards(im, all_slots)
    panel(im, SX[0] - 6, SY[2] - 8, SX[3] + SW + 6, SY[3] + SH + 6)
    shadowed(im, fit(guitar, h=232), SX[3] + 40, SY[2] + 8)
    d = ImageDraw.Draw(im)
    tips = ["One voice follows every note you play: bends and vibrato too.",
            "Pick the song's KEY and SCALE, then an INTERVAL: it stays in key.",
            "CHORDS: Fixed Shift moves chords by plain semitones; Hold Note waits.",
            "TRACKING high = follows faster; lower = steadier on noisy parts."]
    for i, t in enumerate(tips):
        d.text((SX[0] + 26, SY[2] + 40 + i * 52), t, font=font("ui", 24), fill=CREAM + (255,), anchor="lm")
    im.save(os.path.join(ASSETS, "bg_harmony.png"))

    # ---- CHOIR page
    im = texture()
    title(im, "the choir")
    slot_cards(im, all_slots)
    panel(im, SX[0] - 6, SY[2] - 8, SX[3] + SW + 6, SY[3] + SH + 6)
    shadowed(im, fit(mic, h=232), SX[3] + 100, SY[2] + 8)
    for k, (x, ch) in enumerate([(SX[2] + 30, red_note), (SX[2] + 150, blue_note)]):
        shadowed(im, fit(ch, h=130 if k == 0 else 104), x, SY[3] - 10)
    d = ImageDraw.Draw(im)
    tips = ["STYLE writes the parts; SINGERS sets how many sing them.",
            "WIDTH spreads them on the stage, DEPTH moves them back.",
            "DETUNE, DRIFT and VIBRATO make each one a different singer."]
    for i, t in enumerate(tips):
        d.text((SX[0] + 26, SY[2] + 50 + i * 60), t, font=font("ui", 24), fill=CREAM + (255,), anchor="lm")
    im.save(os.path.join(ASSETS, "bg_choir.png"))

    # ---- SOUND page: rows 0-2 controls
    im = texture()
    title(im, "vowels, space & levels")
    slot_cards(im, all_slots + [(0, 2), (1, 2)])
    panel(im, SX[2] - 6, SY[2] - 8, SX[3] + SW + 6, SY[3] + SH + 6)
    shadowed(im, fit(red_note, h=220), SX[2] + 40, SY[2] + 16)
    shadowed(im, fit(blue_note, h=150), SX[3] + 40, SY[2] + 60)
    d = ImageDraw.Draw(im)
    d.text((SX[0] + 6, SY[3] + 40), "HOLD freezes what the choir sings into a pad.", font=font("ui", 24), fill=CREAM + (255,), anchor="lm")
    d.text((SX[0] + 6, SY[3] + 76), "VOWEL: Oo - Ah - Ee", font=font("ui", 24), fill=CREAM2 + (255,), anchor="lm")
    im.save(os.path.join(ASSETS, "bg_sound.png"))

    # ---- browser images (Sounds-mode tile 270x110 with the name, track-edit 64x64 circle)
    bdir = os.path.join(PROJECT, "browser_images")
    os.makedirs(bdir, exist_ok=True)
    tile = texture().crop((0, 0, 270, 110))
    dd = ImageDraw.Draw(tile)
    dd.rounded_rectangle((2, 2, 267, 107), 14, outline=CREAM2 + (255,), width=3)
    shadowed(tile, fit(mic, h=96), 8, 7, off=(3, 3))
    shadowed(tile, fit(red_note, h=60), 218, 44, off=(3, 3))
    outlined_text(tile, (150, 44), "GLEE", font("title", 34), CREAM, stroke=3, shadow=RED, anchor="mm", shadow_off=(3, 3))
    outlined_text(tile, (150, 82), "CLUB", font("title", 34), CREAM, stroke=3, shadow=RED, anchor="mm", shadow_off=(3, 3))
    tile.convert("RGB").save(os.path.join(bdir, "soundsmode.png"))
    import sys
    sys.path.insert(0, os.path.join(PROJECT, "..", "..", "tools"))
    import skin_art
    pic = texture().crop((0, 0, 256, 256))
    dp = ImageDraw.Draw(pic)
    dp.rectangle((0, 0, 256, 256), fill=CREAM + (255,))
    rn = fit(red_note, h=210)
    pic.alpha_composite(rn, (128 - rn.width // 2, 24))
    skin_art.track_edit_icon(pic, os.path.join(bdir, "trackedit.png"))
    print("art written to", ASSETS)


if __name__ == "__main__":
    main()
