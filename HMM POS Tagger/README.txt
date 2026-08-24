HMM POS Tagger Dataset
=======================

Files:
- train.csv: training sentences with Universal POS tags (UPOS)
- test.csv: test sentences with gold UPOS tags

Columns:
sentence_id, word, upos

This is a small educational dataset generated in a Universal Dependencies-style
format. It is designed for implementing an HMM POS tagger using only:
pandas, numpy, collections.

For the assignment requirement "Universal Dependencies English EWT", you can
replace these CSV files with the official UD English EWT train/dev/test files
after converting their CoNLL-U columns ID, FORM and UPOS into the three columns
above.
