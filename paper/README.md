# Paper: PACT-Risk at SemEval-2027 Task 10

System description paper. Deadline: February 2027 (tentative; SemEval will announce the exact date).
Limit: 5 pages of content (check the final call); references, Limitations and appendix do not count.

The team is registered for ST3 (policy-guided intervention) only. Severity, harm domains and risk drivers are an intermediate representation; their scores are diagnostics, not subtask results.

## Build

Open `main.tex` as the main document in Overleaf after uploading `paper/`, or run these commands from `paper/`:

```text
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

`acl.sty` and `acl_natbib.bst` come from https://github.com/acl-org/acl-style-files (master).

## Who writes what

| File | Section | Owner |
|---|---|---|
| `sections/00-abstract.tex` | Abstract | Shafwan |
| `sections/01-introduction.tex` | Introduction | Shafwan (lead), Harsh, Dishank |
| `sections/02-system.tex` | System | Shafwan |
| `sections/03-setup.tex` | Experimental setup | Shafwan + Dishank |
| `sections/04-results.tex` | Results | Shafwan (main tables) + Harsh (ablations, cross-model) |
| `sections/04a-diagnostic-evaluation.tex` | Diagnostic Evaluation | Shafwan + Dishank (proposed) |
| `sections/05-analysis.tex` | Analysis | Shafwan + Dishank (error taxonomy, compiler) |
| `sections/06-related.tex` | Related work | Dishank |
| `sections/07-conclusion.tex` | Conclusion | Shafwan (write last) |
| `sections/08-limitations.tex` | Limitations | Dishank |
| `sections/09-ethics.tex` | Ethics Statement | Dishank |
| `sections/10-policy-rule-language.tex` | Appendix A. Policy Rule Language | Harsh + Dishank |
| `sections/11-prompts.tex` | Appendix B. Prompts | Harsh + Dishank |
| `sections/12-reproducibility.tex` | Appendix C. Reproducibility | Harsh + Dishank |
| `sections/13-full-results.tex` | Appendix D. Full Results | Harsh + Dishank |

One file per section, so three people can edit at once without merge conflicts.

## Rules for numbers

- Every number in a table or sentence has a `% source:` comment naming the run file or registry entry it comes from.
- A number not measured yet is `\tbd`, never a guess. Text still to write is `\todo{...}`. Both render in red; none may remain at submission.
- Dev scores appear only for the single frozen-system run. Test scores come only from the official leaderboard.
- Exploration-set (150 items) results are labelled as such; the remaining 370 training items give a replication, not an independent confirmation, because their labels were used in TF-IDF ablations.
- References marked `VERIFY` in `references.bib` were written from memory; check each against the paper before submission.

## Status (19 Dec 2026)

| Section | State |
|---|---|
| Abstract, Introduction | drafted, with placeholders for official test results and ranking |
| System, Experimental Setup | drafted from the implementation |
| Results | Stage C, E101a and E101b filled; test results after 31 Jan |
| Diagnostic Evaluation | Policy-edit pilot reported in Results; independently validated action edits, gold-risk comparisons and cross-model tests planned |
| Analysis | negative results drafted; error taxonomy (E303) and compiler (H4) to come |
| Related work | drafted from abstracts; full papers still to be read |
| Appendix | skeleton |
