"""Run the original suite unchanged followed by v2 tests, in fresh processes."""
import subprocess
from pathlib import Path
import sys
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    for base in [root/'kit',root]:
        subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=base,check=True)
