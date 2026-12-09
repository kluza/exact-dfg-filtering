"""TrueType copies of Latin Modern Roman 10 (regular, bold) for the figures (dfgx.figures.style).

The article is set in Latin Modern; the figures use the same design so that both match.
matplotlib embeds TrueType fonts cleanly as Type 42 (``pdf.fonttype = 42``), but not the
CFF outlines of the OpenType release, so the outlines are converted to quadratic curves
(fontTools cu2qu). As the GUST Font License requests for derived works, the copies carry a
new name, "DFGX Roman", and new file names; see ``src/dfgx/figures/fonts/README.md``.

usage: python tools/fonts/make_figure_fonts.py SOURCE_DIR OUT_DIR
       (SOURCE_DIR: the folder with lmroman10-regular.otf and lmroman10-bold.otf, e.g.
       texmf/fonts/opentype/public/lm of TeX Live, Latin Modern 2.005)
"""
from __future__ import annotations

import sys
from pathlib import Path

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

FAMILY = "DFGX Roman"
STYLES = {"regular": ("lmroman10-regular.otf", "Regular"), "bold": ("lmroman10-bold.otf", "Bold")}


def to_truetype(font: TTFont, max_err: float = 1.0) -> None:
    """Replace the CFF outlines of ``font`` by quadratic TrueType outlines (in place)."""
    order = font.getGlyphOrder()
    glyph_set = font.getGlyphSet()
    glyphs = {}
    for name in order:
        pen = TTGlyphPen(glyph_set)
        glyph_set[name].draw(Cu2QuPen(pen, max_err, reverse_direction=True))
        glyphs[name] = pen.glyph()
    font["loca"] = newTable("loca")
    font["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder = order
    glyf.glyphs = glyphs
    for tag in ("CFF ", "VORG"):
        if tag in font:
            del font[tag]
    glyf.compile(font)
    hmtx = font["hmtx"]
    for name, g in glyphs.items():
        hmtx[name] = (hmtx[name][0], getattr(g, "xMin", 0))
    maxp = font["maxp"] = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for attr in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
                 "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
        setattr(maxp, attr, 1 if attr == "maxZones" else 0)
    post = font["post"]
    post.formatType, post.extraNames, post.mapping = 2.0, [], {}
    post.glyphOrder = order
    font.sfntVersion = "\x00\x01\x00\x00"


def rename(font: TTFont, style: str) -> None:
    full = f"{FAMILY} {style}" if style != "Regular" else f"{FAMILY}"
    ps = f"{FAMILY.replace(' ', '')}-{style}"
    names = {1: FAMILY, 2: style, 3: f"{ps};converted from Latin Modern Roman 10", 4: full, 6: ps,
             16: FAMILY, 17: style}
    table = font["name"]
    table.names = [n for n in table.names if n.nameID not in names]
    for nid, text in names.items():
        table.setName(text, nid, 3, 1, 0x409)
        table.setName(text, nid, 1, 0, 0)


def main(argv=None) -> None:
    src, out = (Path(a) for a in (argv or sys.argv[1:]))
    out.mkdir(parents=True, exist_ok=True)
    for key, (file, style) in STYLES.items():
        font = TTFont(src / file)
        to_truetype(font)
        rename(font, style)
        font.save(out / f"dfgxroman-{key}.ttf")
        print(out / f"dfgxroman-{key}.ttf")


if __name__ == "__main__":
    main()
