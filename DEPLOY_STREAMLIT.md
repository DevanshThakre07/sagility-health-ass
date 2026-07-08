# Deploy Streamlit App (Streamlit Community Cloud)

This folder contains everything needed to host the **analysis summary app** instead of a Word/PPT.

## What gets deployed

Included in the public repo:
- `streamlit_app.py` — interactive summary dashboard
- `requirements.txt`
- `.streamlit/config.toml`
- Analysis charts (`*.png`)
- `Devansh Thakre_Submission.csv` — prediction output only

**Not included** (proprietary):
- `Case Study/` raw training and unseen data
- Case study `.docx`

---

## Step 1 — Test locally

```bash
cd /Users/devanshthakre/Documents/sagility
PYTHONPATH=./deps /opt/homebrew/bin/python3.12 -m streamlit run streamlit_app.py
```

Open: http://localhost:8501

---

## Step 2 — Push to GitHub

```bash
cd /Users/devanshthakre/Documents/sagility
git init
git add streamlit_app.py requirements.txt .streamlit/config.toml .gitignore *.png "Devansh Thakre_Submission.csv" DEPLOY_STREAMLIT.md
git commit -m "Add healthcare fraud detection Streamlit summary app"
gh auth login
gh repo create healthcare-fraud-streamlit --public --source=. --remote=origin --push
```

Use a **private repo** if your evaluator allows login-only access. Streamlit Community Cloud supports private repos on free tier.

---

## Step 3 — Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io/
2. Sign in with GitHub
3. Click **New app**
4. Select your repository
5. Set **Main file path** to: `streamlit_app.py`
6. Click **Deploy**

Your hosted link will look like:

```
https://<app-name>-<username>.streamlit.app/
```

Example:
```
https://healthcare-fraud-streamlit-devanshthakre007.streamlit.app/
```

---

## Step 4 — Submit the link

Include this hosted URL in your case-study submission email/document along with:
- `Devansh Thakre_Submission.csv`
- `Devansh Thakre_Submission.html`

---

## App sections

1. **Overview** — problem statement and approach
2. **EDA** — charts and dataset summary
3. **Features** — engineering and selection
4. **Modeling** — model comparison and evaluation
5. **Predictions** — unseen provider scoring summary
6. **Recommendations** — business actions and ROI

---

## Troubleshooting

- **App crashes on deploy:** ensure `requirements.txt` is in repo root
- **Images missing:** commit all `*.png` files
- **Submission table empty:** commit `Devansh Thakre_Submission.csv`
- **GitHub auth error:** run `gh auth login` and retry
