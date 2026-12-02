# Multimodal NLP for Deepfake Detection and Explainable Content Verification

**CSET 346 – Natural Language Processing · Course project** **Scope.** This project performs *dataset-defined multimodal misinformation / content classification* on Fakeddit Reddit posts (title \+ image). It does **not** detect AI-generated faces or videos and does **not** verify the factual truth of arbitrary claims. Fakeddit's "Manipulated Content" class consists of human-edited Photoshop Battles derivatives.

## Results at a glance (test set, n \= 2,986; all values measured)

| Model | Seeds | Accuracy | Macro-F1 | ROC-AUC |
| :---- | :---- | :---- | :---- | :---- |
| DistilBERT, fine-tuned (text) | 1 | 0.8051 | 0.8033 | 0.8790 |
| ResNet-50, layer4 fine-tuned (image) | 1 | 0.6899 | 0.6897 | 0.7628 |
| Text, frozen head | 3 | 0.7839 ± 0.0004 | 0.7813 ± 0.0005 | 0.8600 |
| Image, frozen head | 3 | 0.6798 ± 0.0042 | 0.6766 ± 0.0056 | 0.7533 |
| C1 concatenation fusion | 3 | 0.7930 ± 0.0035 | 0.7908 ± 0.0035 | 0.8706 |
| C2 cross-attention fusion | 3 | 0.7850 ± 0.0040 | 0.7835 ± 0.0037 | 0.8697 |

## Repository layout

```
fakeddit-multimodal/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/        # 01_data_inspection, 03_preprocessing, 04_baselines, 05_fusion, 06_explainability, 07_experiments, 08_demo
├── src/              # preprocessing.py (tokenizer + image transforms)
├── demo/             # demo_core.py, app.py, calibration.json (Gradio app)
├── data_documentation/  # label_map.json, dataset_stats.json, quotas.csv, exclusion_log.csv
├── data/splits/      # train.csv / val.csv / test.csv (IDs, labels, text, URLs only — no images)
├── models/           # README.md pointing to checkpoint locations (not committed)
├── results/          # metrics JSON/CSV, predictions, per-phase outputs
├── figures/          # confusion matrices, curves, uncertainty plots, galleries, demo screenshots
├── paper/            # IEEE paper (.docx, .pdf, main.tex)
└── presentation/     # slides (.pptx)
```

### Not committed (privacy / size) — see `.gitignore`

* **Images** (`images/`, `images_selected.tar`, \~518 MB) — Reddit/Imgur content owned by posters; never redistributed.  
* **Model checkpoints** and cached **features** — kept on Google Drive only.  
* **Original Fakeddit TSVs** — download from [https\://github.com/entitize/Fakeddit](https://github.com/entitize/Fakeddit) instead of committing.

## Setup and reproduction

See the notebooks in order (01 → 03 → 04 → 05 → 06 → 07 → 08). Each mounts Google Drive and expects `BASE = /content/drive/MyDrive/<your folder>/fakeddit_work`. Full details, timings and the demo launch command are in this README's earlier revision / the project report.

## Citation

K. Nakamura, S. Levy, and W. Y. Wang, "Fakeddit: A new multimodal benchmark dataset for fine-grained fake news detection," LREC 2020\. [https\://aclanthology.org/2020.lrec-1.755/](https://aclanthology.org/2020.lrec-1.755/)