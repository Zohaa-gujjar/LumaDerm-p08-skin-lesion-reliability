# Person 2 package (Moteba)

Copy into the repo root, keeping folders (REPLACES models.py and train.py; Person 1's B0/B1 results are unchanged, verified bit-for-bit):

    models.py  train.py  gradcam.py  person2_experiments.py  make_p2_tables.py  HANDOFF_2.md
    tests/  notebooks/moteba_person2.ipynb  report/ (sec4, sec5, references_person2.bib)

Then: git add, commit, push -> open notebooks/moteba_person2.ipynb on Kaggle (GPU T4, Internet on) and run it top to bottom.
Tests (no GPU or data needed):  python tests/test_orchestration.py
