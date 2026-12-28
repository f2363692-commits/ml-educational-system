#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
  مشغل المنصة التعليمية الذكية (Streamlit UI + Browser Auto-Launcher)
================================================================================
"""

import os
import sys
import time
import webbrowser
import subprocess
from pathlib import Path
from threading import Timer

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[0]

def open_browser():
    time.sleep(1.8)
    print("🌐 فتح الواجهة الرئيسية للنظام في المتصفح...")
    webbrowser.open("http://localhost:8501")

def main():
    os.chdir(str(PROJECT_ROOT))
    print("=" * 68)
    print("🚀 تشغيل نظام التحليلات التعليمية والتوصية الذكية للمدارس")
    print("📍 الواجهة الرئيسية: http://localhost:8501")
    print("🎯 صفحة اختبار المعدل: http://localhost:8501/GPA_Prediction")
    print("⚠️ صفحة رادار الإنذار: http://localhost:8501/Early_Warning_Radar")
    print("=" * 68)
    
    Timer(1.5, open_browser).start()
    
    # Run Streamlit
    cmd = [
        sys.executable,
        "-m", "streamlit", "run",
        "app/Home.py",
        "--server.port", "8501",
        "--server.headless", "true"
    ]
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
