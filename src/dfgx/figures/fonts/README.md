# Fonts of the figures

`dfgxroman-regular.ttf` and `dfgxroman-bold.ttf` ("DFGX Roman") are TrueType conversions of
Latin Modern Roman 10, Regular and Bold (version 2.005, B. Jackowski and J. M. Nowacki,
GUST e-foundry), the typeface of the article's text. The figures use them so that their
lettering matches the text (`dfgx.figures.style`).

Only the outline format and the names differ from the originals: the CFF outlines are
converted to quadratic TrueType outlines, which matplotlib embeds as Type 42 fonts, and, as
the GUST Font License requests for derived works, the fonts and files carry new names. The
conversion is `tools/fonts/make_figure_fonts.py`.

License: GUST Font License (`GUST-FONT-LICENSE.txt`), i.e. the LaTeX Project Public License
1.3c or later. The original fonts: https://www.gust.org.pl/projects/e-foundry/latin-modern
