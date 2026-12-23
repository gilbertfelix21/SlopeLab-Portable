"""One-time setup in a private virtual environment followed by offline launch."""
from pathlib import Path
import subprocess
import os
import sys

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ['PYTHONUTF8']='1'
env=ROOT/'.venv'
py=env/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
if sys.version_info < (3,9):
    sys.exit('Please install Python 3.12 from python.org and retry.')
if not py.is_file():
    print('Creating the local Python environment...',flush=True)
    subprocess.check_call([sys.executable,'-m','venv',str(env)])
lite='--lite' in sys.argv
modules='numpy' if lite else 'numpy, scipy, streamlit, plotly'
if subprocess.call([str(py),'-c','import '+modules],stderr=subprocess.DEVNULL):
    print('Installing dependencies for this PC. Internet is required for setup.',flush=True)
    requirements=['numpy>=1.24,<3'] if lite else ['-r','requirements.txt']
    subprocess.check_call([str(py),'-m','pip','install',*requirements])
sys.exit(subprocess.call([str(py),'launch.py',*sys.argv[1:]]))
