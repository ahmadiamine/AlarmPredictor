# Which toxicity alarms would this molecule set off?

**Amine Ahmadi** &middot; [GitHub](https://github.com/ahmadiamine) &middot; [LinkedIn](https://www.linkedin.com/in/mohamed-amine-ahmadi-29288b2b0/)

`Python · PyTorch · RDKit · scikit-learn · WebAssembly`

Predicts all twelve Tox21 toxicity assays at once from a molecule's structure,
using a multi-task neural network with a masked loss. Compared honestly against
a random forest and a logistic regression on a scaffold split.

**[Try it in your browser →](https://ahmadiamine.github.io/admet-toxicity-prediction/)** — paste
any molecule, see twelve alarms.

![Twelve alarms, three models](results/model_comparison.png)

---

## The headline, stated plainly

**The random forest wins.** 0.745 against 0.707 on validation, averaged across
the twelve assays. That is a documented result at this dataset size, not a
surprise, and this README is not going to bury it.

**But the network's own claim holds.** Sharing one body across the twelve assays
and masking the missing labels is worth **+0.042 ROC-AUC** over the identical
network trained one assay at a time — consistent across five random seeds, with
a spread of 0.003.

So the project answers two different questions, and gets a different answer to
each:

| Question | Answer |
|---|---|
| Should you deploy a neural network here? | No. Use the forest. |
| Do multi-task sharing and masking do what they claim? | Yes, clearly. |

![What sharing and masking are worth](results/single_vs_multi.png)

## The results in full

Mean ROC-AUC across the twelve assays, on molecules whose chemical skeleton
appears nowhere in training:

| Model | Reads | Validation | Test |
|---|---|---|---|
| Logistic regression | 12 measured properties | 0.711 | 0.690 |
| **Random forest** | 2,048 structural pieces | **0.745** | **0.699** |
| Neural net, one per alarm | no sharing, blanks dropped | 0.665 ±0.001 | 0.629 ±0.001 |
| Neural net, multi-task | shared body, blanks masked | 0.707 ±0.003 | 0.671 ±0.003 |

The winner was chosen on **validation**. The test column was computed once, at
the end, and did not influence any decision.

---

## The problem

Human cells carry built-in alarms. Some fire when a molecule impersonates a
hormone; others fire when the cell is being damaged — oxidative stress, DNA
damage, mitochondrial failure. The **Tox21** programme (NIH, EPA, FDA) ran
thousands of compounds through twelve of these assays and published everything.

One drug candidate in three fails on toxicity, often after years of work. A
model that ranks which compounds to test first is worth real money and real
time.

## What's in here

```
admet-toxicity-prediction/
├── data/
│   └── tox21_clean.csv          7,381 molecules x 12 assays, holes intact
├── src/
│   ├── fetch_data.py            download and clean
│   ├── features.py              descriptors and Morgan fingerprints
│   ├── split.py                 scaffold split into three piles
│   ├── baselines.py             logistic regression and random forest
│   ├── train_nn.py              the multi-task network, masked loss
│   ├── single_vs_multi.py       the controlled experiment
│   ├── export_web.py            weights + calibration for the browser
│   └── plot.py                  the figures
├── tests/
│   └── test_browser_parity.py   browser vs PyTorch, every molecule
├── docs/                        the website (GitHub Pages serves this)
└── results/                     metrics, figures, trained weights
```

## Run it

```bash
git clone https://github.com/ahmadiamine/admet-toxicity-prediction.git
cd admet-toxicity-prediction
pip install -r requirements.txt

cd src
python fetch_data.py        # download and clean
python split.py             # check the split
python baselines.py         # ~80 seconds
python train_nn.py          # ~60 seconds, 5 seeds, CPU is fine
python single_vs_multi.py   # the controlled experiment, ~10 minutes
python plot.py
```

No GPU needed. The whole thing runs on a laptop in about fifteen minutes.

---

## Each step, explained

### Step 1 — Clean the data, and keep the holes

```
read 7,831 records
  268 dropped as unparseable or out of scope
  122 duplicate records merged
   60 molecules dropped for contradictory labels
→ 7,381 molecules, 73,504 measured labels, 17.0% of cells empty
```

Three things happen, identically for every record:

**Salts are split off.** 245 entries contain a dot, meaning separate pieces in
the same jar — `CCCCCCCC(=O)[O-].CCCCCCCC(=O)[O-].[Zn+2]` is zinc octanoate. We
keep the largest fragment. *(Honest wrinkle: for a zinc salt the metal may be
the active part, and this rule discards it. It's the standard convention, not
always the right one.)*

**Duplicates are merged.** The same molecule can be written several valid ways.
Canonicalising makes twins identical strings, and merging them produces a *more
complete* row than either alone.

**Contradictions are dropped.** Same molecule, same assay, opposite results.
There is no principled way to choose, so both go.

**What does not happen: no blank is ever filled.** 17% of cells are empty before
cleaning and 17% after. A zero means "measured, nothing happened"; a blank means
"nobody looked". Confusing the two would invent ~16,000 fake clean results and
push every model towards answering "safe".

![Where the measurements are missing](results/label_gaps.png)

### Step 2 — Split by scaffold, into three piles

```
7,381 molecules, 2,219 distinct Murcko scaffolds
  train 4,428 (60%)  valid 1,476 (20%)  test 1,477 (20%)
  scaffold overlap between any two piles: 0
```

Molecules are grouped by their core ring system and whole groups go to one pile.
Without this, a molecule's close analogue sits in training while the molecule
itself sits in test, and the model scores well by recognising a family rather
than learning chemistry.

**Three piles, not two.** Validation picks the winning model; test is opened
once at the end. Choosing a model by its test score makes that score optimistic —
you picked whichever model suited those particular molecules.

One consequence worth reporting: scaffold splitting leaves the rarer chemistry
in the evaluation piles, and that chemistry is more often toxic. SR-ARE is 12.4%
positive in training and 24.4% in test. The test set is genuinely harder than
the training set, which is part of why every number here is lower than figures
you'll see quoted from random splits.

### Step 3 — Turn molecules into numbers, two ways

**12 descriptors** — weight, logP, polar surface area, ring counts. Readable,
and the same vocabulary chemists use. Blurry: two unrelated molecules can share
all twelve values.

**2,048-bit Morgan fingerprint** — every atom with whatever sits within two
bonds of it switches on one slot. Specific, and unreadable on its own.

### Step 4 — The two baselines

Twelve separate models per method, one per assay. Each can only use molecules
measured in its own assay, so **6,964 training rows are discarded** across the
twelve — real laboratory measurements, binned because of a gap in a different
column.

That number is the whole motivation for the next step.

### Step 5 — The multi-task network

```
2048 pieces → 256 → 128 → 12 heads
dropout 0.7, input dropout 0.2, lr 1e-4, weight decay 1e-3
```

Two things no separate model can do:

**Sharing.** The body is learned once and used by all twelve heads. NR-AR and
NR-AR-LBD are literally the same receptor measured two ways; separate models
learn it twice from scratch.

**Masking.** Every molecule produces twelve outputs, but only measured cells are
graded. The error on a blank is multiplied by zero — it contributes nothing and
corrects nothing. A molecule with nine of twelve results still trains the body.

```python
per_cell = binary_cross_entropy_with_logits(logits, targets,
                                            pos_weight=pw, reduction="none")
loss = (per_cell * mask).sum() / mask.sum()
```

Four lines. The idea is bigger than the code.

Settings were chosen by a sweep **on validation only**. Five seeds are run
because one run can win by luck, and the reported figure is the mean and spread.

### Step 6 — The experiment that justifies the architecture

Comparing against a random forest cannot test the multi-task claim — too many
things differ at once. So `single_vs_multi.py` compares the network against
*itself*: identical architecture, settings, epochs, seeds and splits. The only
difference is sharing and masking.

```
single-task   0.665 ±0.001 valid    0.629 ±0.001 test
multi-task    0.707 ±0.003 valid    0.671 ±0.003 test
gain          +0.043                +0.042
```

Every seed, same direction. That gap is attributable to exactly one thing.

### Step 7 — Calibrate, then ship

Training used a positive-class weight of up to 50, because some assays fire for
only 2.6% of molecules. That rescues the ranking but wrecks the numbers — every
output drifts to the middle, and a harmless molecule reads 0.5.

**Platt scaling**, fitted on validation only, maps raw scores back to honest
probabilities. It's monotonic, so no ROC-AUC anywhere in this project changes;
only the number on the dial moves. Ethanol now reads 0.13 at worst instead of
0.50.

The site runs the **network, not the winning forest** — twelve forests of five
hundred trees cannot run in a web page, while the network is 559,000 numbers and
2.2 MB. That trade-off is stated on the page itself. The best model and the
shippable model are often not the same one.

A hand-written port can silently disagree with the model it came from, so the
JavaScript is tested against PyTorch:

```
compared 7,385 molecules x 12 assays
largest difference in fingerprint bits set:  0
largest difference in predicted probability: 1.2e-07
PASS
```

---

## Does it behave sensibly?

Molecules with known profiles, run through the finished model:

| Molecule | Top predictions |
|---|---|
| **Estradiol** (the actual hormone) | Estrogen receptor **0.88**, ER-LBD **0.88** |
| **Nitrobenzene** | Mitochondrial 0.32, AhR 0.30, oxidative stress 0.26 — hormone alarms all below 0.08 |
| **Ethanol** | everything below 0.13 |

Estradiol lighting up both estrogen assays and nothing else is the model getting
the biology right. Nitroaromatics hitting stress pathways and not hormone
receptors is also correct.

**An honest miss:** bisphenol A is a known weak estrogen mimic, and the model
ranks mitochondrial damage above its estrogen score. The signal is there but not
where it should be.

## Honest limitations

1. **Twelve alarms is not all of toxicity.** Liver damage — the most common
   reason drugs are withdrawn — is absent, as are heart rhythm (hERG), kidney
   damage and allergic reactions. Scoring low on all twelve is not "safe".
2. **These alarms fired in a dish.** Cultured cells have no liver, no immune
   system, no bloodstream. Molecules that only become toxic after the body
   transforms them are invisible here.
3. **The threshold was a human decision.** Somebody chose how much signal counts
   as "fired". Move it and some labels flip.
4. **The deployed model is not the best model.** Stated above and on the site.
5. **Nothing here has touched a cell.** A prediction is a reason to run the
   assay, not a result.

## Possible next steps

- Chemprop or a graph neural network, under the identical protocol — the natural
  next opponent for the forest.
- ChemBERTa or MolFormer embeddings instead of fingerprints.
- Does multi-task sharing still help once the backbone is stronger? The +0.042
  may shrink as the model gets better at each task alone.
- Run the model over the ~16,000 unmeasured cells and rank which the lab should
  fill in first.

## Data and references

- **Tox21** — NIH/NCATS, NTP, EPA and FDA; released via the 2014 Tox21 Data
  Challenge and distributed in [MoleculeNet](https://moleculenet.org/).
- **Murcko scaffolds** — Bemis & Murcko (1996), *J. Med. Chem.* 39:2887–2893.
- **Morgan fingerprints** — Rogers & Hahn (2010), *J. Chem. Inf. Model.* 50:742–754.
- **Platt scaling** — Platt (1999), *Advances in Large Margin Classifiers*.
- **Chemistry toolkit** — [RDKit](https://www.rdkit.org/), in Python and as
  WebAssembly in the browser.

## License

MIT — see [LICENSE](LICENSE).
