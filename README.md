# iPepFound

iPepFound is a peptide foundation model pretrained on **233 million peptides**
from the human proteome and 198 viral proteomes. It uses shared peptide
representations to predict proteasomal cleavage, TAP transport,
peptide–MHC class I binding, complex stability, antigen presentation, and
immunogenicity.

![iPepFound architecture showing the peptide-only and MHC-dependent pathways for six prediction tasks](ipepfound-architecture.png)

## Quick start

Use Python 3.10 and run these commands from the repository root to download
the antigen presentation (AP) model from [Zenodo v2](https://doi.org/10.5281/zenodo.25398866)
and score the two peptides in [examples/peptides.csv](examples/peptides.csv).

```bash
python -m pip install -r requirements.txt
python scripts/download_weights.py --task ap
python scripts/predict.py --in examples/peptides.csv --out scored.csv --tasks ap
```

Open `scored.csv` to see the input columns and an `ap` column with scores of
approximately 0.999 and 0.882, in input order. Prediction uses a CUDA GPU
when available. Add `--device cpu` to the prediction command to run on CPU.
You can score your own peptides without downloading the training data.

## Download datasets

Zenodo v2 includes individual CSV files for each dataset split and the
pretraining corpus. Use
[scripts/download_data.py](scripts/download_data.py) to list the files and
download the immunogenicity training set and MANAFEST test set.

```bash
python scripts/download_data.py --list
python scripts/download_data.py --file ipepfound_imm_train.csv \
    --file ipepfound_imm_test_manafest.csv
```

Repeat `--file` for multiple files or use `--dest` to change the default
`data/` directory, which Git ignores. The downloader resumes interrupted
transfers and verifies file sizes and Zenodo MD5 checksums.

| Task | Test datasets |
|---|---|
| `clv` | Ziegler Dataset A |
| `tap` | DeepTAP DS613 |
| `stab` | IEDB SPEARMINT holdout and SPEARMINT discovery |
| `bd` | Anthem and Bonsack HPV16 E6/E7 |
| `ap` | Pyke monoallelic |
| `imm` | IEDB microbial antigens, BigMHC neoepitope and MANAFEST |

Split filenames follow `ipepfound_<task>[_<stage>][_<fold>]_<split>[_<dataset>].csv`,
so they remain unique in a single directory. Examples include
`ipepfound_bd_test_bonsack_hpv16_e6_e7.csv` and `ipepfound_tap_fold0_train.csv`.
STAB uses `s1_discovery` and `s2` for the two stages.
Parse `meta` as JSON where present. In converted tables, `\N` denotes a missing value. The
pretraining corpus is available separately as `ipepfound_pretraining_corpus.h5`.

For the BigMHC and MUNIS presentation tests and NeoPrecis CEDAR, use the
original sources below.

### Dataset sources

| Data | Source |
|---|---|
| Cleavage | [Ziegler et al.](https://github.com/ziegler-ingo/cleavage_benchmark) |
| TAP | [DeepTAP DS613](https://doi.org/10.1016/j.compbiomed.2023.107247) |
| Binding | [Anthem](https://github.com/17shutao/Anthem), [Bonsack HPV](https://doi.org/10.1158/2326-6066.CIR-18-0584) |
| Stability | [SPEARMINT](https://github.com/dhuvik/spearmint) |
| Presentation | [Pyke/SHERPA](https://www.sciencedirect.com/science/article/pii/S1535947623000154), [BigMHC](https://github.com/KarchinLab/bigmhc), [MUNIS](https://github.com/jwohlwend/munis) |
| Immunogenicity | [BigMHC](https://github.com/KarchinLab/bigmhc), [HLApollo BM8](https://doi.org/10.5281/zenodo.11075178), [NeoPrecis CEDAR](https://doi.org/10.1038/s41467-026-68651-6) |

Third-party datasets and sequences retain their original licences and citation
requirements.

## Score peptides

Supply a CSV or TSV with `peptide` and, for allele-dependent tasks, `allele`.
The input and output filenames independently select the delimiter. Use
`.tsv` or `.txt` for tabs and `.csv` for commas.
If a requested score column already exists, prediction stops before scoring.
Rename or remove the existing column to continue.

```csv
peptide,allele,clv_window
GILGFVFTL,HLA-A*02:01,GFVFTLTVPS
NLVPMVATV,HLA-A*02:01,PMVATVQGQN
```

Choose one or more tasks with `--tasks`. Peptides, cleavage windows and
flanks accept the 20 standard residue letters `ACDEFGHIKLMNPQRSTVWY` in
either case. Ambiguous or unsupported letters cause an error before scoring.
Peptides longer than 14 residues are rejected. IMM requires 8–14 residues.
Cleavage uses only the window described below. Alleles must match an entry
in `MHC_pseudo.dat` after normalization.

```bash
python scripts/download_weights.py --task ap --task imm
python scripts/predict.py --in examples/peptides.csv --out scored.csv --tasks ap imm
```

Omit `--tasks` to run all seven default tasks.

```bash
python scripts/download_weights.py --all
python scripts/predict.py --in examples/peptides.csv --out scored.csv
```

Use `--batch-size` to limit the number of rows per model batch across
all selected tasks. Lower it if GPU memory is limited. Defaults are 64 for
TAP, 256 for both stability tasks, 4,096 for IMM heads and 1,024 for other
tasks. The IMM encoder processes at most 2,048 rows at once and respects
smaller limits, including when padding. Changing batch size can slightly
change scores.

## Model assets

The downloader creates `weights/` locally. Git ignores this directory.
For a custom location, pass `--dest /path/to/weights` to the downloader and
set `IPEPFOUND_WEIGHTS=/path/to/weights` for prediction.

Every task includes `ipepfound_backbone.pt`, `ipepfound_backbone.yaml`, and
`MHC_pseudo.dat`. Assay-conditioned stability includes the FiLM heads and
their two base checkpoints. Use `--all` for all distributed model assets.

Downloads resume after interruption and verify file size, Zenodo MD5, and
the [SHA-256 checksums](scripts/CHECKSUMS.sha256) shipped with this release.
Use `python scripts/predict.py --list` to check local files offline. It reads
each asset once and reports a task as verified only when every required
file matches the release SHA-256 manifest. This verifies file contents
without loading the models. To verify
existing files against Zenodo, run
`python scripts/download_weights.py --task ap --verify-only` for AP or replace
`--task ap` with `--all` for the full bundle.

Both download scripts use Zenodo v2 by default. Set `IPEPFOUND_ZENODO_RECORD`
to select a different record.

## Inference methods

| Task | Output | Allele required | How scores are combined |
|---|---|---|---|
| `ap` | Antigen presentation | Yes | Single checkpoint |
| `bd` | MHC binding | Yes | Mean of four probabilities (Anthem) |
| `imm` | Immunogenicity | Yes | Mean of five head probabilities |
| `clv` | C-terminal cleavage | No | Mean of two sigmoid scores |
| `stab` | Stability in hours (`stab_hours`) | Yes | Mean of nine predictions in log1p space, converted back to hours |
| `stab_iedb` | Assay-conditioned stability (`stab_iedb_hours`) | Yes | Mean of eight FiLM predictions in log1p space, converted back to hours |
| `tap` | TAP transport | No | Mean of five gradient-boosting predictions using PCA on residue embeddings |
| `bd_bonsack` | MHC binding (opt-in) | Yes | Mean of five probabilities (Bonsack HPV) |

Use `--tasks bd_bonsack` to select the optional binding ensemble. AP and both BD
ensembles use the `EL_SA` loader identifier for checkpoint compatibility.
The weight downloader accepts hyphens or underscores in task names.
Use underscores with `predict.py`.

**Cleavage.** Supply `clv_window` with one to six residues ending at the cleavage
site followed by four downstream residues. Alternatively, supply `c_flank`.
The scorer joins the last six peptide residues to the first four flank residues.

**Assay-conditioned stability.** The `assay` column accepts `SPA`, `Purified_Fluor`,
`Cellular_Fluor`, or `Other`. Supply temperature in degrees Celsius in `temperature_C`.
Use `--assay` and `--temp` when the corresponding columns are absent. The defaults
are `SPA` and 37 °C. Missing or nonnumeric values in an existing temperature
column use 37 °C.

```bash
python scripts/download_weights.py --task stab_iedb --task imm
python scripts/predict.py --tasks stab_iedb imm --assay Purified_Fluor --temp 25 \
    --in examples/peptides.csv --out scored.tsv
```

**Immunogenicity.** The default output column is `imm`. Use `--imm-column s_imm`
for the legacy name. On small CPU jobs, `--no-pad` skips padding IMM batches to
2,048 rows and may shift scores by about 0.0001. To check that every IMM head returns valid
probabilities, run the self-test.

```bash
python scripts/predict.py --tasks imm --self-test
```

## Examples

### Patient-specific neoantigen prioritization

This example illustrates the manuscript’s *Patient-specific neoantigen analysis*
using synthetic, pre-scored candidates. It requires no model weights or patient
data and does not reproduce the clinical cohort or its reported outcomes.

For your own candidates, include `patient_id` and `mutation_id` alongside
`peptide` and `allele`. Pass the CSV or TSV output of
`predict.py --tasks ap imm` directly to `prioritize_neoantigens.py --in`.
The script accepts `ap` and `imm` or their legacy names `s_ap` and `s_imm`.
Provide only one column for each score. The shortlist retains the legacy
column names for compatibility.

Run from the repository root.

```bash
python scripts/prioritize_neoantigens.py \
    --in examples/neoantigen_candidates.csv \
    --out prioritized_neoantigens.csv
```

Each row of the [example input](examples/neoantigen_candidates.csv) identifies a
candidate by `patient_id` and `mutation_id` and supplies presentation (`s_ap`) and
immunogenicity (`s_imm`) scores. For each mutation within a patient, the script
takes the maximum of each score separately. Both scores must be finite.
Use a positive `--size`, a `--trim` at least as large as `--size`, and a
`--tail` between zero and `--size`.

The first 19 slots per patient follow presentation rank. The manuscript’s joint
ranking rule selects one additional mutation for the final slot.
Tied presentation scores follow the order in which mutations first appear
in the input. Tied IMM scores and tied joint ranks favor the earlier
presentation rank.

The example produces 40 rows across two synthetic patients. Each row records
the patient, mutation, both scores, slot (`slot`), and selection rule (`entered_on`).

### Triangular relational inference

`scripts/tri.py` ranks residue triads by their contributions to one
triangle-multiplication update in iPepFoundIMM. Add `--reference` to compare
two peptides. The scores describe the model’s computation and do not
establish physical three-body interactions. By default, selection stops at
80% coverage or 50 triads, whichever comes first.

```bash
python scripts/tri.py --peptide KLVVVGADGV --reference KLVVVGAGGV \
    --allele 'HLA-A*02:01' --out triads.csv
```

## Citation and licence

Minuk Ma and Jiarui Ding. *A peptide foundation model across the MHC class I
pathway improves neoantigen prioritization.*

The [Zenodo model record for v2](https://doi.org/10.5281/zenodo.25398866)
contains the iPepFound weights and datasets. The [all-versions DOI](https://doi.org/10.5281/zenodo.23775276)
points to the latest published release.

[CC BY-NC 4.0](LICENSE) applies only to the iPepFound authors’ code and
trained model weights. It excludes all datasets, including the pretraining
corpus and the training, validation and test splits. Third-party data and
sequences retain their original terms, including requirements to credit the
source, even when we reformat, filter or combine them.

The licence excludes `MHC_pseudo.dat`, the HLA lookup table used during training.
Of its 11,861 allele names, 11,859 have identical 34-residue pseudo-sequences
under the same names in the NetMHCpan 4.1 installation we compared against.
The two additional names are `HLA-A31:01:02` and `HLA-C1201`.

When using this table, cite the prediction method and HLA sequence database.

- [Reynisson et al., NetMHCpan-4.1 and NetMHCIIpan-4.0](https://doi.org/10.1093/nar/gkaa379),
  *Nucleic Acids Research* 48(W1), W449–W454 (2020).
- [Robinson et al., IPD-IMGT/HLA Database](https://doi.org/10.1093/nar/gkz950),
  *Nucleic Acids Research* 48(D1), D948–D955 (2020).
