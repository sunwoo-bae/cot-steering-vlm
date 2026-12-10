"""Split a one-page poster PDF into A4 portrait tiles at 100% scale (vector, no rasterizing).

Each tile is centered on its A4 page with crop marks at the tile corners and a
"Tile i / N | Row r of R, column c of C" label, so the printed pages can be trimmed
along the marks and butted together.

usage: tile_poster_a4.py POSTER.pdf OUT.pdf [--margin-mm 10]
"""
import argparse
import math

import pymupdf as fitz

MM = 72 / 25.4
A4_W, A4_H = 210 * MM, 297 * MM

ap = argparse.ArgumentParser()
ap.add_argument("poster")
ap.add_argument("out")
ap.add_argument("--margin-mm", type=float, default=10.0, help="minimum white border on each A4 side")
args = ap.parse_args()

src = fitz.open(args.poster)
assert len(src) == 1, f"expected a one-page poster, got {len(src)} pages"
pw, ph = src[0].rect.width, src[0].rect.height

margin = args.margin_mm * MM
footer = 8 * MM  # room for the label under the tile
cols = math.ceil(pw / (A4_W - 2 * margin))
rows = math.ceil(ph / (A4_H - 2 * margin - footer))
tw, th = pw / cols, ph / rows
print(f"poster {pw / MM / 10:.1f} x {ph / MM / 10:.1f} cm -> {cols} x {rows} = {cols * rows} A4 pages, "
      f"tile {tw / MM / 10:.1f} x {th / MM / 10:.1f} cm, scale 100%")

out = fitz.open()
n = cols * rows
mark, gap = 5 * MM, 1.5 * MM
for r in range(rows):
    for c in range(cols):
        page = out.new_page(width=A4_W, height=A4_H)
        x0 = (A4_W - tw) / 2
        y0 = (A4_H - footer - th) / 2
        dst = fitz.Rect(x0, y0, x0 + tw, y0 + th)
        clip = fitz.Rect(c * tw, r * th, (c + 1) * tw, (r + 1) * th)
        page.show_pdf_page(dst, src, 0, clip=clip)
        # crop marks just outside each tile corner
        for cx, sx in ((dst.x0, -1), (dst.x1, 1)):
            for cy, sy in ((dst.y0, -1), (dst.y1, 1)):
                page.draw_line((cx + sx * gap, cy), (cx + sx * (gap + mark), cy), color=(0.5, 0.5, 0.5), width=0.4)
                page.draw_line((cx, cy + sy * gap), (cx, cy + sy * (gap + mark)), color=(0.5, 0.5, 0.5), width=0.4)
        i = r * cols + c + 1
        label = f"Tile {i:02d} / {n}  |  Row {r + 1} of {rows}, column {c + 1} of {cols}"
        w = fitz.get_text_length(label, fontname="helv", fontsize=7)
        page.insert_text(((A4_W - w) / 2, dst.y1 + gap + mark + 4 * MM), label,
                         fontname="helv", fontsize=7, color=(0.4, 0.4, 0.4))

out.save(args.out, garbage=3, deflate=True)
print("wrote", args.out)
