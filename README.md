# Static adversarial data augmentation for BERT on AG News: gain, source, and the transfer-evaluation pitfall

Code, pre-registration records and results for the paper

> L. Chaban, İ. Yoncacı. *AG News'te BERT için Statik Adversaryal Veri Artırması: İki Kelime-İkame Saldırısında Kazanç, Kaynağı ve Transfer Değerlendirmesinin Yanılgısı*
> (Static adversarial data augmentation for BERT on AG News: gain under two word-substitution attacks, its source, and the transfer-evaluation pitfall). Manuscript, 2026.

<p align="center"><img src="docs/figures/main_result.png" width="760" alt="Accuracy under attack of each model on validation and test, TextFooler and PWWS"></p>

**Figure 1.** Accuracy under attack (AuA) per model. Open markers: single seeds; bar and line: mean ± SD over 3 seeds (H02 is a single ensemble). Top row: validation; bottom row: the single test opening. H04 was run on validation only, after the test opening, as an exploratory control.
B = BERT-base baseline, H01 = static TextFooler ADA, H03 = FreeLB (K = 2), H02 = logit ensemble of the three baseline seeds, H04 = matched random substitution.

## Summary

9,386 TextFooler adversarial examples, generated once against a BERT-base-uncased baseline from a 10% subset of the training set, are added to AG News training data (+8.2%). The fine-tuning script and its hyperparameters stay unchanged. With 3 seeds and a single test opening, adaptive attacks give:

- **TextFooler AuA 17.6 → 46.3** (+28.7 pp, p = 0.004); **PWWS AuA 36.0 → 59.0** (+23.0 pp, p = 0.001), with no measurable cost in clean accuracy (+0.25 pp, p = 0.07).
- A **matched random substitution control** (same source examples, same number of changed words, same TextFooler candidate space, positions and candidates drawn independently of the model) recovers only **R = 0.22** of the gain (validation, exploratory).
- **Transfer evaluation** with texts generated against the baseline overstates AuA by +38.3 to +48.8 pp on models other than the source and makes FreeLB look robust; under adaptive attack it is not distinguishable from the baseline.

## Main result (test, single opening)

AuA and clean accuracy in %, mean ± SD over 3 paired seeds; D = method − B in percentage points; p from a two-sided paired t-test (n = 3); CI from a sample bootstrap (10,000 resamples).

| Measure                 | B            | H01 (ADA)        | H03 (FreeLB) | H02 (ensemble, n = 1) | D (H01 − B) | 95% CI of D   | p     |
|:------------------------|:------------:|:----------------:|:------------:|:---------------------:|:-----------:|:-------------:|:-----:|
| Clean accuracy (7,600)  | 94.60 ± 0.12 | 94.84 ± 0.14     | 94.76 ± 0.24 | 94.87                 | +0.25       |               | 0.074 |
| TextFooler AuA (1,000)  | 17.6 ± 1.8   | **46.3 ± 1.8**   | 21.2 ± 2.2   | 16.1                  | **+28.7**   | [26.4, 31.0]  | 0.004 |
| PWWS AuA (500)          | 36.0 ± 2.3   | **59.0 ± 1.1**   | 38.7 ± 3.0   | 35.0                  | **+23.0**   | [19.9, 26.1]  | 0.001 |

<p align="center"><img src="docs/figures/transfer.png" width="700" alt="Adaptive versus transfer TextFooler accuracy on test"></p>

**Figure 2.** Test TextFooler AuA: filled marker = adaptive attack against the model itself; open marker = successful attack texts of B seed 0 passed to the model (transfer). Labels give the inflation in pp. H01 is in-source (its training data were generated against B seed 0); one ensemble member is B seed 0.

## Quick check (no GPU, no data)

```bash
pip install numpy scipy
python tools/verify_preregistration.py   # hypothesis cards, test plan, test subsets and analysis scripts unchanged since pre-registration
python tools/check_numbers.py            # recomputes the numbers above from sonuclar/
```

`check_numbers.py` compares every value with `expected_numbers.json`.

## Full reproduction

All measured runs used Kaggle with 2 × Tesla T4 (fp16); see `env/kaggle/` for the image and `pip freeze`.

1. **Environment.** `env/requirements-kaggle.lock` (measurement) or `env/requirements.lock` (local CPU steps). The baseline is the unmodified `run_classification.py` of Hugging Face Transformers v4.57.6; TextAttack 0.3.10 recipes (`TextFoolerJin2019`, `PWWSRen2019`) are used unmodified. Runtime wrappers are documented in `rakip/YAMALAR.md`, setup in `rakip/KURULUM.md` and `env/KURULUM.md`.
2. **Data.** `HF_HOME=data/hf_cache python scripts/veri_indir.py --ws .` downloads AG News (`fancyzhx/ag_news`, revision `eb185aa`); `python scripts/veri_analiz.py --ws .` writes the seed-2026 validation split and the leakage-filtered clean test indices; `python scripts/saldiri_alt_kume.py` writes the fixed attack subsets. The resulting index files are already in `data/splits/` and are covered by the pre-registration hashes.
3. **ADA examples (H01).** `varyantlar/H01_ada10/uret_ada.py` attacks the 11,400 source examples against B seed 0; the 9,386 successful outputs are in `varyantlar/H01_ada10/ada_ornekleri.jsonl` (SHA-256 in `ada_ornekleri.sha256`).
4. **Matched random substitution (H04).** `varyantlar/H04_rastgele_ikame/uret_rastgele.py` (no model queries; a guard wrapper raises on any forward pass); output in `varyantlar/H04_rastgele_ikame/ada_ornekleri.jsonl`.
5. **Training and attacks.** The pre-registered command lines are in `kuyruk/*.jsonl` (one file per round; `k5-test.jsonl` is the final test) and are run by the Kaggle notebooks in `colab/` (instructions: `colab/KAGGLE-TALIMAT.md`). FreeLB is `varyantlar/H03_freelb/freelb_trainer.py`, the ensemble attack `varyantlar/H02_ensemble/ens_saldiri.py`.
6. **Analysis.** `python scripts/k5_karar.py` (pre-registered decision rule) writes `sonuclar/k5-karar-sayilar.json`; `scripts/h04_karar.py` writes `sonuclar/h04-karar.json`; error analysis and breakdowns: `k35_hata_analizi.py`, `hata_kirilim.py`, `ablasyon_tablo.py`.

Run outputs (checkpoints, per-example predictions, full attack logs) are not stored in this repository because of their size.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | data download and analysis, attack evaluation, Kaggle steps, decision scripts |
| `varyantlar/` | the tested methods H01–H04 with their generated training data |
| `hipotezler/` | pre-registered hypothesis cards, run order and SHA-256 records |
| `kuyruk/` | pre-registered run queues and the expectations written before each run |
| `sonuclar/` | aggregated results: final test, development rounds, H04, replication, human validity check |
| `rakip/` | how the baseline was installed and run, and every runtime wrapper |
| `colab/` | Kaggle notebooks, run instructions and the test-lock record |
| `env/` | package locks and the Kaggle environment |
| `data/` | data manifest and split indices (AG News text is not redistributed) |
| `tools/` | verification scripts for this repository |
| `docs/figures/` | figures shown in this README |

File names are in Turkish. The terms that recur:

| Turkish | Meaning | Turkish | Meaning |
|---|---|---|---|
| `hipotez`, `kart` | hypothesis, hypothesis card | `rakip` | baseline (competitor) |
| `ONKAYIT` | pre-registration | `varyant` | variant |
| `kuyruk` | run queue | `sonuc` | result |
| `beklenti` | expectation written before a run | `tahlil` | analysis |
| `tur` | development round | `hata analizi` | error analysis |
| `saldırı` | attack | `rastgele ikame` | random substitution |
| `geçerlilik` | validity (human check) | `kilit` | lock (test opening) |
| `K3` / `K4` / `K5` | replication / development / final test phase | `karar` | decision |

## License and data

Code in `scripts/`, `varyantlar/` and `tools/` is released under the MIT License (`LICENSE`). Results and documentation are released under CC BY 4.0.
AG News is obtained from the Hugging Face Hub; only row indices and the generated adversarial / random-substitution texts derived from it are included here. Pre-trained weights (BERT-base-uncased) are downloaded from their original source.

## Citation

```bibtex
@article{chaban2026agnewsada,
  title  = {{AG News}'te {BERT} i{\c{c}}in Statik Adversaryal Veri Art{\i}rmas{\i}: {\.I}ki Kelime-{\.I}kame Sald{\i}r{\i}s{\i}nda Kazan{\c{c}}, Kayna{\u{g}}{\i} ve Transfer De{\u{g}}erlendirmesinin Yan{\i}lg{\i}s{\i}},
  author = {Chaban, Liliia and Yonca{\c{c}}{\i}, {\.I}lker},
  year   = {2026},
  note   = {Manuscript}
}
```

Contact: Liliia Chaban (250801901@ostimteknik.edu.tr), Department of Software Engineering, Ostim Technical University.
