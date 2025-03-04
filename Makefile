main.pdf.open: main.pdf
	open !$

%.pdf: %.tex refs.bib
	pdflatex $<
	biber $*
	pdflatex $<
	pdflatex $<
