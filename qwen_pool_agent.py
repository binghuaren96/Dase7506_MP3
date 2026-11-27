from functools import lru_cache
import os
from pathlib import Path
from qwen_pool_model import PoolModel

@lru_cache(maxsize=1)
def load_model():
    return PoolModel(Path(os.environ["MP3_BASE_MODEL"]), Path(os.environ["MP3_ADAPTER_DIR"]),
                     "cpu", Path(os.environ["MP3_GENERATION_LOG"]))


