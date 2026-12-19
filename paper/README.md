# Paper: PACT-Risk at SemEval-2027 Task 10

System description paper. Deadline: February 2027 (tentative; SemEval will announce the exact date).
Limit: 5 pages of content (check the final call); references, Limitations and appendix do not count.

## Build

No LaTeX is needed in the repo. Either upload `paper/` to Overleaf, or run locally:

    pdflatex main && bibtex main && pdflatex main && pdflatex main

`acl.sty` and `acl_natbib.bst` come from https://github.com/acl-org/acl-style-files (master).

## Who writes what

| File | Section | Owner |
|---|---|---|
| `sections/00-abstract.tex` | Abstract | Shafwan (write last) |
| `sections/01-introduction.tex` | Introduction | all three, first draft Shafwan |
| `sections/02-system.tex` | System | Shafwan |
| `sections/03-setup.tex` | Experimental setup | Shafwan + Dishank |
| `sections/04-results.tex` | Results | Shafwan (main tables) + Harsh (ablations, cross-model) |
| `sections/05-analysis.tex` | Analysis | Shafwan + Dishank (error taxonomy, compiler) |
| `sections/06-related.tex` | Related work | Dishank |
| `sections/07-conclusion.tex` | Conclusion | Shafwan (write last) |
| `sections/08-limitations.tex` | Limitations, ethics | Dishank |
| `sections/09-appendix.tex` | Appendix | Harsh + Dishank |

One file per section, so three people can edit at once without merge conflicts.

## Rules for numbers

- Every number in a table or sentence has a `% source:` comment naming the run file or registry entry it comes from.
- A number not measured yet is `\tbd`, never a guess. Text still to write is `\todo{...}`. Both render in red; none may remain at submission.
- Dev scores appear only for the single frozen-system run. Test scores come only from the official leaderboard.
- Exploration-set (150 items) results are labelled as such; confirmatory claims cite the 370-item confirmation set.
- References marked `VERIFY` in `references.bib` were written from memory; check each against the paper before submission.

## Status (19 Dec 2026)

| Section | State |
|---|---|
| System, setup | drafted from the implementation |
| Results | Stage C and E101a tables filled; E101b (Direct on new policies) running; test results after 31 Jan |
| Analysis | negative results drafted; error taxonomy (E303) and compiler (H4) to come |
| Related work | skeleton; literature audit not started |
| Appendix | skeleton |
