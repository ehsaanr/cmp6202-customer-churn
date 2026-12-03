# Customer Churn Prediction — CMP6202

Reproducible materials for **Predicting Customer Churn in the Telecommunications Industry Using Machine Learning**.

## Contents

- `docs/CMP6202_Individual_Report.docx`: report in the supplied CMP6202 section sequence, with the report charts inserted, three certificate evidence images, and a reflection section to review and personalise.
- `notebooks/Customer_Churn.ipynb`: annotated notebook with the completed run outputs and a chart-export cell.
- `src/customer_churn.py`: Python analysis and chart-export script.
- `Customer Churn.csv`: the dataset used by the notebook and script.
- `outputs/figures/`: five chart images already embedded in the report.
- `evidence/certificates/`: the three completed Simplilearn certificate page images.
- `requirements.txt`: Python dependencies.
- `data/README.md`: dataset citation and licence.
- `docs/CHART_INSERTION_GUIDE.md`: chart descriptions and the report figures they accompany.

## Dataset

Iranian Churn, UCI Machine Learning Repository (2020), DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), CC BY 4.0. The included CSV may be shared and adapted with attribution. See `data/README.md` for the full citation and licence.

## Reproduce

Install Python 3.10 or later, then run:

```bash
python -m pip install -r requirements.txt
python src/customer_churn.py
```

The script saves figures to `outputs/figures/` and numerical summaries to `outputs/`. In Colab, the first code cell downloads the original CSV directly from UCI, so a separate manual upload is not needed. Run all cells in order; the final cell downloads `cmp6202_report_charts.zip`. The exact files and figure numbers are listed in `docs/CHART_INSERTION_GUIDE.md`. The five chart files are: `call_failure.png`, `subscription_length.png`, `seconds_of_use.png`, `correlations.png` and `permutation_importance.png`.

## Use and scope

ChatGPT, accessed through Codex, assisted with code adaptation/debugging, chart generation, analysis checks and report drafting. The notebook was rerun against the cited UCI data, and key counts, metrics and figures were checked against its outputs. This package is for practice and review; the author should verify, understand and take ownership of any material before using it.

## Results

The tuned Random Forest recorded test accuracy 0.944, precision 0.771, recall 0.910, F1 0.835 and ROC-AUC 0.973. It identified 81 of 89 churners, missed eight and produced 24 false positives. These results come from one split of one provider's data and do not establish performance on other providers or future cohorts.
