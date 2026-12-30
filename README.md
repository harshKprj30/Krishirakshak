# KrishiRakshak
Detects crop leaf diseases from a photo (38 classes, 14 crops), estimates 3-day fungal risk from weather, and maps reported cases.

## Tech Stack
Python, PyTorch, timm (fine-tuned EfficientNet-B0), Streamlit, SQLAlchemy, Open-Meteo API

## Results
| Test | Result |
|---|---|
| Lab photos (PlantVillage, 1140) | 94.7% accuracy |
| Field photos (PlantDoc, 236) | 68.2% accuracy |
| Field leaves accepted by the leaf filter | 89.4% |
| Non-leaf images rejected (small sample) | 20 of 20 |

Accuracy is measured without the leaf filter.

## Run Locally
Needs Python 3.12 or newer.
```bash
git clone https://github.com/harshKprj30/krishirakshak.git
cd krishirakshak
python -m venv .venv
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Reports are saved to a local SQLite file. On a cloud host, set `DATABASE_URL` to a Postgres database so they persist.

## Limitations
- About 1 in 3 field photos is misclassified: confirm results with an expert.
- About 1 in 10 real leaf photos may be rejected by the leaf filter.
- Only trained crops and diseases are recognised.
- The weather rule is not field validated.

## Retrain
Next to this folder, clone [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) as `d` and [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) as `doc`. Then run `python ft.py` followed by `python gate.py` (needs `pip install scikit-image scikit-learn`). `weights.pth` holds the starting pretrained weights.

**Live demo:** https://krishirakshakgit-e2nakeyk3fxvzzs3ehmcfb.streamlit.app
