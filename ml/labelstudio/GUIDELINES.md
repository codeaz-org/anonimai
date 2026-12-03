# Labelling guidelines (gold test set)

Goal: 300–500 real-looking Romanian medical documents, labelled by hand. They
become the **gold** test set; every gold number in the dashboard comes from them.

**Never label real patient documents on a cloud service.** Write the documents
yourself, adapt public templates, or use documents you are allowed to use.
Run Label Studio locally (`pip install label-studio && label-studio start`).
`data/gold/` is gitignored, so these files never go to git by accident.

## What to mark

| Label | Mark | Do not include |
|---|---|---|
| PERSON_PATIENT | the patient's name, any form: "Maria Pop", "Mariei", "Popescului", "POP M." | titles ("dna", "pacienta"), the word "lui" |
| PERSON_STAFF | doctors, nurses, biologists, any staff name | "Dr.", "As.", "Prof." |
| CNP | the 13 digits, including spaces/dots/line breaks between them | "CNP:" |
| DATE_OF_BIRTH | the patient's birth date | "n." / "născut la" |
| DATE | every other date (admission, exam, prescription…) | times of day |
| AGE | the number only: in "54 de ani" mark `54` | "ani" |
| PHONE | the whole number incl. +40 / brackets | "tel." |
| EMAIL | the whole address | |
| ADDRESS | street + number + block/apartment + town/county, as one span | "domiciliat în" |
| FACILITY | hospital, clinic, lab, practice names | generic words alone ("secția") |
| RECORD_ID | observation sheet, exam, prescription, patient IDs: the identifier only | "Nr.", "FO" when it is a prefix word |
| INSURANCE_ID | health-insurance card / insured code (if not a CNP) | |
| IBAN | the whole IBAN, with its spaces | |

Rules of thumb:
- If you are unsure whether something identifies a person, label it. Recall
  matters more than precision for this product.
- Spans never overlap. Pick the most specific label.
- Set **Text quality** to `ocr_noise` if the text came from a scan / OCR.
  The no-diacritics, inflected-name and split-CNP slices are detected
  automatically.

## Workflow

1. Put one `.txt` per document in `data/gold/raw/`.
2. `python -m ml.labelstudio.convert to-ls --src data/gold/raw --out data/gold/tasks.json --prelabel`
3. Label Studio: create project → Settings → Labeling Interface → Code → paste
   `ml/labelstudio/config.xml` → Import `data/gold/tasks.json`.
4. Label. The rule pre-labels appear as predictions: accept, fix or delete.
5. Export → JSON → save as `data/gold/export.json`.
6. `python -m ml.labelstudio.convert from-ls --src data/gold/export.json --out data/gold/gold.jsonl`
7. `make eval GOLD=data/gold/gold.jsonl`
