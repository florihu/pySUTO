# Style sheet for tutorial chapters

This sheet is for the authors of the notebooks in `src/pysuto/tutorial/`. A chapter that follows it is *converted*. `tests/test_tutorial_notebooks.py` lists the converted chapters in `CONVERTED` and checks, for each of them, the rules marked **(test)**. The list ends as all eleven chapters. Chapter 00 is the model: copy its shapes.

## Reader

The main text speaks to a researcher in industrial ecology or material flow analysis who is new to pySUTO. Theory of the reconciliation goes in a "Going deeper" box.

## The header

Every chapter opens with one markdown cell. It holds, in this order:

1. The title: `# NN · Name`.
2. One plain sentence that says what the chapter is for, in words a newcomer knows. It comes before any "Stage N takes ..." sentence. **(test)**
3. Learning goals, as the list "After this chapter you can:" with two to four items. **(test)**
4. A time estimate: "**Time:** About N minutes." **(test)**
5. A breadcrumb of six items joined by arrows, with the chapter's own item in bold: `You are here: Stage 3 of 6: feeds → prior → **rows** → QP → posterior → PSUT`. A chapter outside the six stages adds a seventh item: chapter 00 writes "before the pipeline: **the world**" in front of the six, and chapters 09 and 10 write "after the pipeline: **the bridge**" and "after the pipeline: **your case**" behind them. **(test)**
6. The sentence "Stage N takes ... and returns ..." closes the header cell. A chapter outside the six stages writes "Chapter NN takes ... and returns ...".

The pipeline figure of chapter 00 (`pipeline.svg`, drawn by `tools/draw_pipeline.py`) shows the same six items. Do not draw a second figure.

## References

- Define a term inline where it is first used, and link it to `GLOSSARY.md`. No second glossary ships.
- Use one word for one thing: a *source* is an agency, a *feed* is a source after Stage 1, a *row* is a constraint row. Call a line of a table an *entry*.
- Every link to the repository points to the `main` branch on GitHub: `https://github.com/florihu/pySUTO/blob/main/...`. **(test)**
- The main text carries no bare ADR number, copper run id or issue number. At most it carries a link. **(test)**
- ADR numbers, copper run ids and issue numbers go inside a "Going deeper" box, written as `<details><summary>Going deeper: ...</summary>`.
- Cite an assumption as "assumption N", with the number of the README list [What the framework assumes](https://github.com/florihu/pySUTO/blob/main/README.md#what-the-framework-assumes). Do not write "A3": the manuscript uses A1 to B3 for the answers to its research questions. **(test)** Chapter 00 explains the twelve assumptions in plain words, and no chapter cites one before it.

## The exercise form

- The exercise text opens with `**Exercise N.M**` and names the check, `toy_score.check_N_M`.
- The exercise cell is a skeleton: the reader's names are assigned `...`, and the cell ends with the check call. **(test)**

  ```python
  answer = ...        # your answer, with its unit
  print(toy_score.check_N_M(answer))
  ```
- The shipped output of that cell is the line "not attempted". **(test)** A check that is given `...` returns this line and raises nothing, so *Run All* stays clean.
- A code cell never prints the solution. **(test)** The text tells the reader that `toy_score.solution("N.M")` prints the reference, and the reader runs it.
- The reference answer lives in one function, `_ref_N_M`, in `toy_score.py`. The notebook never holds a copy.
- An interpret exercise is multiple choice: the reader sets `answer = "b"`. Its check explains every option, the right one and the wrong ones.
- Every chapter has at least one exercise that is not a recomputation: a prediction or an interpretation.
- Do not write "Cover the next cell". **(test)**

## How to convert a chapter

1. Write the test change first: add the chapter number to `CONVERTED`. The test is red.
2. Edit the source and markdown cells of the notebook. Never edit an output by hand.
3. Refresh with `python tools/refresh_tutorial.py`, and run `tests/test_tutorial_notebooks.py`.
4. Write each new sentence by the rules of CLAUDE.md section 5: short, active, one meaning for each word.
