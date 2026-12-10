.PHONY: all tables figures pdf release-assets clean

PYTHON ?= $(shell if [ -x ../.venv/bin/python ]; then echo ../.venv/bin/python; else echo python3; fi)
LATEXMK ?= latexmk
VERSION ?= v0.1.0-dev
SOURCE_DATE_EPOCH ?= $(shell git log -1 --format=%ct 2>/dev/null || date +%s)
REPO_ROOT := $(abspath ..)
RELEASE_DIR := $(REPO_ROOT)/release

all: tables figures pdf

tables:
	$(PYTHON) generate_tables.py

figures:
	$(PYTHON) generate_figures.py

pdf: tables figures main.tex references.bib
	@if command -v $(LATEXMK) >/dev/null 2>&1; then \
		$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex; \
	elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex && \
		bibtex main && \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex && \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex; \
	elif command -v tectonic >/dev/null 2>&1; then \
		tectonic -X compile main.tex; \
	else \
		echo "Error: latexmk, pdflatex+bibtex, or tectonic required to compile main.tex." >&2; \
		exit 1; \
	fi

release-assets: tables figures main.tex references.bib
	@mkdir -p $(RELEASE_DIR)
	@printf '\\pdfinfoomitdate=1\\pdfsuppressptexinfo=-1\\pdftrailerid{}\\input{main.tex}\n' > release_main.tex
	@if command -v $(LATEXMK) >/dev/null 2>&1; then \
		SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) FORCE_SOURCE_DATE=1 \
		$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -jobname=scry-$(VERSION) release_main.tex; \
	elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then \
		SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode -halt-on-error -jobname=scry-$(VERSION) release_main.tex && \
		bibtex scry-$(VERSION) && \
		SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode -halt-on-error -jobname=scry-$(VERSION) release_main.tex && \
		SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode -halt-on-error -jobname=scry-$(VERSION) release_main.tex; \
	elif command -v tectonic >/dev/null 2>&1; then \
		SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) tectonic -X compile release_main.tex && mv release_main.pdf scry-$(VERSION).pdf; \
	else \
		echo "Error: latexmk, pdflatex+bibtex, or tectonic required to build release PDF." >&2; \
		exit 1; \
	fi
	@mv scry-$(VERSION).pdf $(RELEASE_DIR)/scry-$(VERSION).pdf
	@rm -f release_main.tex scry-$(VERSION).aux scry-$(VERSION).bbl scry-$(VERSION).blg scry-$(VERSION).log scry-$(VERSION).out scry-$(VERSION).toc scry-$(VERSION).fls scry-$(VERSION).fdb_latexmk
	@cd $(RELEASE_DIR) && sha256sum scry-$(VERSION).pdf > SHA256SUMS.txt
	@echo "Built release assets in $(RELEASE_DIR):"
	@cat $(RELEASE_DIR)/SHA256SUMS.txt
	@echo "Bundled artifacts manifest digest:"
	@cd $(REPO_ROOT) && sha256sum artifacts/SHA256SUMS.json

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.fls main.fdb_latexmk \
	      release_main.* scry-*.aux scry-*.bbl scry-*.blg scry-*.log scry-*.out scry-*.fls scry-*.fdb_latexmk
