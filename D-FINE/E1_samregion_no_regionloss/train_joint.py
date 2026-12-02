import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from E0_no_samregion.train_joint import main

if __name__ == '__main__':
    main('E1')
