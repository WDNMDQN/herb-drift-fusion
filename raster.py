from PIL import ImageFont, Image, ImageDraw
import numpy as np, csv
from scipy.ndimage import convolve, label

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def thin(p):
    # Zhang-Suen
    b = p.astype(np.int16)
    for k in range(32):
        old = b.sum()
        for phase in range(2):
            N = b[:-2, 1:-1]
            NE = b[:-2, 2:]
            E = b[1:-1, 2:]
            SE = b[2:, 2:]
            S = b[2:, 1:-1]
            SW = b[2:, :-2]
            W = b[1:-1, :-2]
            NW = b[:-2, :-2]
            nb = [N, NE, E, SE, S, SW, W, NW, N]
            cnt = sum(nb[:-1])
            tr = sum((b1 > b2).astype("i2") for b1, b2 in zip(nb, nb[1:]))
            mask = (
                (N * E * S + E * S * W == 0)
                if phase == 0
                else (N * E * W + N * S * W == 0)
            )
            b[1:-1, 1:-1][(cnt >= 2) & (cnt <= 6) & (tr == 1) & mask] = 0
        if old == b.sum():
            break
    return b


def render(fontpath=FONT):
    font = ImageFont.truetype(fontpath, 128, index=2)
    names = [
        h for i, h in list(csv.reader(open("data/items.csv", encoding="utf-8-sig")))[1:]
    ]
    rows = {}
    for h in names:
        if h[0] in rows:
            continue
        im = Image.new("L", (160, 180), 0)
        ImageDraw.Draw(im).text((80, 90), h[0], font=font, fill=255, anchor="mm")
        p = (np.array(im) > 128).astype("i2")
        a = p.sum()
        per = np.abs(np.diff(p, axis=1)).sum() + np.abs(np.diff(p, axis=0)).sum()
        cc = label(p, np.ones((3, 3)))[1]
        holes = label(1 - p)[1] - 1
        b = thin(p)
        n = convolve(b, np.ones((3, 3), int))
        tips = ((b == 1) & (n == 2)).sum()
        # 每个开端及交叉点提供轨迹段的估计
        rows[h[0]] = [a, per, cc, holes, tips, b.sum()]
    return np.stack([rows[h[0]] for h in names])


if __name__ == "__main__":
    m = render()
    np.save("geom.npy", m)
