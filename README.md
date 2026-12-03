# Customer Churn Prediction — CMP6202 Practice Project

This repository contains the reproducible materials for **Predicting Customer Churn in the Telecommunications Industry Using Machine Learning**.

## Contents

- `docs/CMP6202_Individual_Report.docx`: Word report in the supplied CMP6202 section sequence. It embeds the available project charts and all three certificate images. It includes clearly labelled spaces for five additional screenshots that still need to be captured from the rendered notebook.
- `notebooks/Customer_Churn.ipynb`: annotated notebook with recorded execution outputs.
- `src/customer_churn.py`: Python analysis and chart export code.
- `outputs/figures/`: currently available chart images.
- `evidence/certificates/`: the three Simplilearn certificate page images shown in Appendix A.
- `requirements.txt`: Python dependencies.
- `data/README.md`: dataset download and licence instructions.

## Dataset

Iranian Churn dataset, UCI Machine Learning Repository (2020), DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), CC BY 4.0. The raw CSV is not redistributed. Download it from the [UCI dataset page](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) and place it in the repository root as `Customer Churn.csv` or `data.csv`.

## Reproduce

Install Python 3.10 or later, then run:

```bash
python -m pip install -r requirements.txt
python src/customer_churn.py
```

The script writes figures to `outputs/figures/` and numerical summaries to `outputs/`. For Colab, open the notebook, upload the CSV and run cells in order. If Colab renames a duplicate upload, rename it to `Customer Churn.csv` or `data.csv`. The notebook uses a fixed seed and stratified split; the test set is held out from model selection.

## Results

The tuned Random Forest recorded test accuracy 0.944, precision 0.771, recall 0.910, F1 0.835 and ROC-AUC 0.973. It identified 81 of 89 churners, missed eight and produced 24 false positives. These results come from one split of one provider's data and do not establish performance on other providers or future cohorts.

## AI use and practice status

This is an AI-assisted practice project. ChatGPT supported planning, coding, analysis, visualisations and drafting. It should not be presented as independently completed university assessment work. The project owner remains responsible for reviewing and understanding the material.
