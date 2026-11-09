# Vendored texmf tree: packages newer than the host TeX Live (e.g.
# algpseudocodex, which postdates TeX Live 2019) live under ./texmf so the
# build is self-contained on any box.  Prepended to the .sty search path;
# the trailing ':' keeps the system default path.
TEXINPUTS := $(CURDIR)/texmf//:
export TEXINPUTS

# Portable PDF viewer: xdg-open (Linux) or open (macOS).  Override: make OPEN=...
OPEN ?= $(shell command -v xdg-open >/dev/null 2>&1 && echo xdg-open || echo open)

# Default target builds only — `make` succeeds on headless boxes (no viewer).
.PHONY: all open
all: main.pdf

open: main.pdf
	$(OPEN) main.pdf

# Backward-compatible "build then open".
main.pdf.open: main.pdf
	$(OPEN) $<

# Standalone notes with NO bibliography (no biblatex => no .bcf): the generic
# rule below runs biber, which would fail with "Cannot find '<name>.bcf'".  Give
# them explicit biber-free rules (an explicit target overrides the pattern rule).
tkfdp-reversibility-note.pdf: tkfdp-reversibility-note.tex
	pdflatex $<
	pdflatex $<

# The quarantined appendices are \input'ed by main.tex, so they are sources of
# main.pdf -- but the pattern rule below lists only %.tex and refs.bib, so WITHOUT
# this line an appendix-only edit does NOT rebuild main.pdf and the PDF silently
# goes stale (a `make` that prints nothing and exits 0 while the edit is absent
# from the output -- the same shape as a stale compiled artifact).  DERIVED from
# main.tex's \input lines rather than hand-listed, so a new appendix cannot be
# forgotten here.  Prerequisites only: the pattern rule still supplies the recipe.
MAIN_INPUTS := $(shell sed -n 's/^\\input{\([a-z0-9-]*\)}.*/\1.tex/p' main.tex)
main.pdf: $(MAIN_INPUTS)

%.pdf: %.tex refs.bib
	pdflatex $<
	biber $*
	pdflatex $<
	pdflatex $<
