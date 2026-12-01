# Reference implementation (unmodified)

`src/labels.py`, `src/testset.py`, `src/evaluate.py` and `src/__init__.py` are copied without changes from
https://github.com/otto-de/recsys-dataset at commit `f404284240ac654d0b924b2fabec0aea7b23f168`,
under the MIT licence in `LICENSE`.

They are used only by the tests, which check that the vectorised implementation in `src/gvcr/`
produces exactly the same splits, labels and scores.
