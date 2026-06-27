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

%.pdf: %.tex refs.bib
	pdflatex $<
	biber $*
	pdflatex $<
	pdflatex $<
