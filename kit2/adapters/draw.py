"""One set of names, colours and time notation for every figure and clip. t = seconds since the start of the drive (the kit's own t)."""
from lib import *
from PIL import Image, ImageDraw, ImageFont
NAME = {"A": "A 원본", "F": "F 평면", "Bi": "B 한 위치 (ideal)", "Ci": "C 두 위치 (ideal)", "Ba": "B 한 위치 (auto)", "Ca": "C 두 위치 (auto)", "PRED": "PRED 예측 깊이", "REF": "REF 정답 깊이"}
COL = {"A": (165, 165, 165), "Bi": (200, 170, 90), "Ci": (70, 140, 255), "Ca": (235, 90, 70), "PRED": (235, 90, 70), "REF": (90, 190, 110)}
CAMK = ("왼쪽", "앞", "오른쪽", "뒤"); BG = (18, 20, 24); INK = (236, 238, 241); DIM = (165, 171, 180); EVT = (255, 210, 90)
def fnt(s, bold=False): return ImageFont.truetype(str(WORK / "font.ttc"), s, index=6 if bold else 0)
def bright(a, g=1.3): return Image.fromarray(np.clip(np.asarray(a).astype(np.float32) * g, 0, 255).astype(np.uint8))
def orient(T, nr, tg):
    """Section axes for display: seen from above, the line's "up" follows the car's heading as in the full maps. Last value: sign for offsets (+ = right)."""
    tg = tg if tg @ T[:2, 0] >= 0 else -tg; r = np.array([tg[1], -tg[0]]); return r, tg, 1. if r @ nr > 0 else -1.
def zoom(bev, T, c, nr, tg, P=296, half=1.6):
    """World-fixed window around a section; the painted line stands vertical in the middle."""
    g = (np.arange(P) + .5) / P * 2 * half - half; uu, vv = np.meshgrid(g, -g); wx, wy = c[0] + uu * nr[0] + vv * tg[0], c[1] + uu * nr[1] + vv * tg[1]; f = (wx - T[0, 3]) * T[0, 0] + (wy - T[1, 3]) * T[1, 0]; l = (wx - T[0, 3]) * T[0, 1] + (wy - T[1, 3]) * T[1, 1]
    im = bright(cv2.remap(np.asarray(bev), ((-l + 6) * 40 - .5).astype(np.float32), ((-f + 6) * 40 - .5).astype(np.float32), cv2.INTER_LINEAR, borderValue=(0, 0, 0))); d = ImageDraw.Draw(im); box = np.array([[L_M / 2, W_M / 2], [L_M / 2, -W_M / 2], [-L_M / 2, -W_M / 2], [-L_M / 2, W_M / 2]]) @ T[:2, :2].T + T[:2, 3]; bp = [(((p - c) @ nr + half) / (2 * half) * P, (half - (p - c) @ tg) / (2 * half) * P) for p in box]; d.line(bp + [bp[0]], fill=(90, 220, 255), width=2)
    for s in (-1, 1): y = P / 2 + s * 34; d.polygon([(P / 2, y), (P / 2 - 7, y + s * 14), (P / 2 + 7, y + s * 14)], fill=(90, 255, 120))
    return im
def carmap(bev, P, half_l=L_M / 2, half_w=W_M / 2, fill=None, g=1.3):
    im = bright(bev, g); d = ImageDraw.Draw(im); d.rectangle((240 - half_w * 40, 240 - half_l * 40, 240 + half_w * 40, 240 + half_l * 40), fill=fill, outline=(90, 220, 255), width=2); return im.resize((P, P), Image.LANCZOS)
def two_maps(l, r, keys, cams, tlabel, **kw):
    """Two maps and the four camera inputs; the only text is the method name, the camera name and t."""
    J = Image.new("RGB", (1180, 540), BG); d = ImageDraw.Draw(J)
    for c, (b, k) in enumerate(((l, keys[0]), (r, keys[1]))): x = 20 + c * 480; J.paste(carmap(b, 460, **kw), (x, 60)); d.rectangle((x - 1, 59, x + 460, 520), outline=COL[k], width=2); d.text((x, 30), NAME[k], font=fnt(19, True), fill=COL[k])
    for c in range(4): J.paste(Image.fromarray(np.asarray(cams[c])).resize((148, 111)), (980, 60 + c * 116)); d.text((1134, 64 + c * 116), CAMK[c], font=fnt(14), fill=DIM)
    d.text((1160, 24), tlabel, font=fnt(20, True), fill=INK, anchor="ra"); return J
