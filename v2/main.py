import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ui import PoemGeneratorUI
from utils import log_config

if __name__ == "__main__":
    logger = log_config()
    logger.info("Starting Poem Generator Application")
    app = PoemGeneratorUI()
    app.run()
