# KrishiRakshak
Leaf disease detection (38 classes, 14 crops), 3-day weather risk, alerts and a hotspot map.

Method: pretrained EfficientNet-B0 features + logistic regression.

| Test set | Images | Accuracy |
|---|---|---|
| Lab photos (PlantVillage) | 1140 | 94.4% |
| Field photos (PlantDoc test) | 236 | 58.5% |

## Run Locally
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on GitHub + Streamlit Community Cloud
1. Create a new empty repo on GitHub (e.g. `krishirakshak`).
2. Push this folder:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: KrishiRakshak"
   git branch -M main
   git remote add origin https://github.com/<USERNAME>/krishirakshak.git
   git push -u origin main
   ```
   (`weights.pth` is ~20 MB, under GitHub's 100 MB limit — no Git LFS needed.)
3. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **Create app**:
   - Repository: `<USERNAME>/krishirakshak`
   - Branch: `main`
   - Main file path: `app.py`
   - Click **Deploy**.

## Limits
Field accuracy is low: confirm results with an expert. Only trained classes are recognised. The weather rule is not field validated. No push notifications or login.

## Retrain
Clone https://github.com/spMohanty/PlantVillage-Dataset to `../d` and https://github.com/pratikkayal/PlantDoc-Dataset to `../doc`, then `python train.py`.
