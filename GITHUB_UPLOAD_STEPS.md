# 🚀 How to Upload `VegNex-GitHub` to GitHub

Your clean Git repository (`~22 MB`, source code + runnable datasets + markdown docs, zero screenshots or caches) is ready inside `VegNex-GitHub/`.

## Option 1: Push via Command Line (PowerShell / Git Bash)

1. Go to [GitHub](https://github.com/new) and create a **new empty repository** (for example, `VegNex-Supply-Chain-Optimization`). Do **not** initialize it with a README or `.gitignore` on GitHub since those files already exist locally.
2. Open PowerShell inside this `VegNex-GitHub` folder and run:

```powershell
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPO-NAME>.git
git push -u origin main
```

---

## Option 2: Upload Using GitHub Desktop

1. Open **GitHub Desktop** $\rightarrow$ **File** $\rightarrow$ **Add Local Repository...**
2. Select `D:\SEM 1 PROJECTS\MATHS\maths project new\VegNex-GitHub`.
3. Click **Publish repository** in the top bar, choose Public or Private, and publish.
