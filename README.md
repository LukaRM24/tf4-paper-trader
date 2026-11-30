# TF4-VTR-CHAMP — 100% Free Cloud Paper Trader ($0/month, Laptop Can Stay OFF Forever!)

Runs automatically on **GitHub's free cloud servers** every Monday–Friday at `21:30 UTC` (right after NY & CBOE VIX close), replays any missed days sequentially, updates your `$1,000` paper portfolio, and refreshes your live mobile-friendly web dashboard (`index.html`).

## 60-Second One-Time Setup ($0 Forever)
1. Go to [github.com/new](https://github.com/new) and create a free repository (e.g. `tf4-paper-trader` — **Public** if you want free GitHub Pages live web link, or **Private** if you just want to view CSVs/HTML in GitHub).
2. Open PowerShell inside this `paper_trading` folder and push it once:
   ```powershell
   git init
   git add .
   git commit -m "Start $1,000 TF4-VTR-CHAMP paper trading"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USERNAME>/tf4-paper-trader.git
   git push -u origin main
   ```
3. *(Optional — 15 seconds, free live phone dashboard!)* On GitHub, go to **Settings → Pages → Build and deployment → Source: Deploy from a branch → `main` / `(root)` → Save**. Your live dashboard will auto-update every weekday at:
   `https://<YOUR_USERNAME>.github.io/tf4-paper-trader/`

### Optional Free Add-Ons (Settings → Secrets and variables → Actions)
- **Free Phone Alerts:** Add `DISCORD_WEBHOOK_URL` → gets a Discord ping whenever a trade opens, closes, or stops out.
- **Free Real Paper Broker:** Grab free keys at [app.alpaca.markets](https://app.alpaca.markets) and add `ALPACA_API_KEY` + `ALPACA_SECRET_KEY` → mirrors trades onto Alpaca Paper (`SPY`, `QQQ`, `GLD`, `SLV`).
