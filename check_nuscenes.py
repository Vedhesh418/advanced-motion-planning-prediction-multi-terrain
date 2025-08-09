#!/usr/bin/env python3
"""
Check nuScenes availability and install if needed
"""

try:
    import nuscenes
    print("✅ nuScenes devkit is already installed")
    print(f"Version: {nuscenes.__version__}")
except ImportError:
    print("⚠️ nuScenes devkit not installed - installing now...")
    import subprocess
    import sys
    
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "nuscenes-devkit"], 
                      check=True, capture_output=True, text=True)
        print("✅ nuScenes devkit installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install nuScenes devkit: {e}")
        print("💡 Please install manually with: pip install nuscenes-devkit")
