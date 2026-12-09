.PHONY: verify lean pdf clean

verify:
	python3 scripts/independent_verify.py

lean:
	lean lean/SpecDecodeTreeOTInvariant.lean

pdf:
	tectonic --keep-logs paper/main.tex

clean:
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out paper/*.pdf
