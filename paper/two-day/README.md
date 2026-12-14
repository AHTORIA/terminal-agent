# Identification with anonymous two-day feedback

This working paper concerns the distribution of delayed reports under a specified mathematical model. It makes no claims about the effects of giving advice to people. For the Chinese derivation start at [R37](../../research/R37_TWO_DAY.md), then read the [upper-bound audit](../../research/R37_UPPER_REVIEW.md), [offline construction](../../research/R37_OFFLINE_REVIEW.md), [lattice term](../../research/R37_LATTICE.md) and [priority review](../../research/R37_PRIORITY_AUDIT.md).

## Rebuild

Start in the repository root. Appendix C lists seven checks. They require only Python 3.10+ with assertions enabled. For the vector figures and typeset manuscript use a separate Python environment with ReportLab and Tectonic. The local build used ReportLab 5.0.1 and Tectonic 0.17.0. Tectonic may need to fetch its standard resources the first time. Once cached, use `tectonic -C --keep-logs main.tex` to check an offline build.

~~~sh
python -m pip install reportlab==5.0.1
python -I -B paper/two-day/figures.py build-note37
~~~

Copy `paper/two-day/main.tex` into `build-note37`, change to that directory and run `tectonic --keep-logs main.tex`. The result is `main.pdf`. All three figure panels come from [figures.py](figures.py) and the exact arithmetic code under `experiments/two_day`. No model checkpoints or private files enter this build.

## Verification

The draft contains the full online converse, an explicit compatible dispatcher, asymptotic derivations and the proof of the offline rate. The four-day offline equality uses finite enumeration in [check.py](../../experiments/lookahead_referee/check.py). Supplementary tests compare marginals and calendars directly. The submitted artifact for local review was checked page by page and for missing link targets. It has not been submitted to a venue or externally peer reviewed.
