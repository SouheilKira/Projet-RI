# Where the data files come from

## MEDLINE (MED.ALL, MED.QRY, MED.REL)

The official distribution is the University of Glasgow's test collection, the
one named in the assignment:

* page: http://ir.dcs.gla.ac.uk/resources/test_collections/medl/
* archive: https://ir.dcs.gla.ac.uk/resources/test_collections/medl/med.tar.gz

**The copies in this folder were not downloaded from Glasgow.** That server could
not be reached from the environment in which the project was built, so the three
files were taken from a public GitHub repository that redistributes them
(`yolanda93/information_retrieval_system`, commit
`92075b2748c3eede23af9505e657fb09e6ebd546`; data files only, no code).

They were compared with the copies in two other public repositories
(`chahinez26/IR-Systems-Evaluation`, `Melissabr20/medline-ir-system`):

* MED.REL is byte-identical in all three;
* MED.ALL and MED.QRY are byte-identical to `Melissabr20`, and have the same
  content as `chahinez26` once line endings and trailing spaces are ignored.

This shows the copies agree with each other, not that they match the official
archive. **Before submitting, compare them with an official download.**

SHA-256 of the files used for every result in this project:

| File    | Bytes     | SHA-256 |
|---------|-----------|---------|
| MED.ALL | 1,091,357 | `ff214f631a2720d192b856c79adec6a89b45553fdbbc40cca81209338b38a3bd` |
| MED.QRY | 4,608     | `220aeffdd9970903e669c0c2e94f5a80cf800bd97faacec82ee1e5649eb416ad` |
| MED.REL | 7,408     | `aef5ac922c08d5711ffd525985e03cda4272694e35f646deab90177f329ff575` |

To check, in PowerShell:

```powershell
Get-FileHash data\MED.ALL, data\MED.QRY, data\MED.REL -Algorithm SHA256
```

If the official files give other values, replace the three files, run
`python run_experiments.py` again and update the numbers in the report.  A
difference in line endings alone changes the hash but not the results.

## Stop words (stopwords_english.txt)

The English list of the NLTK `stopwords` corpus (198 words), downloaded from the
`nltk_data` repository.  It is stored with the project so that the results do not
depend on which NLTK data version is installed.
