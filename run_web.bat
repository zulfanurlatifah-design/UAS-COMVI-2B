@echo off
cd /d "%~dp0"
echo ============================================================
echo  P01 - Automatic Document Scanner (Streamlit Web App)
echo  Membuka aplikasi web di browser...
echo ============================================================
python -m streamlit run src\app.py --browser.gatherUsageStats false
pause

