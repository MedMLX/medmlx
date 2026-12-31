"""Host workers shared by independent resampling, copying and compression tasks."""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

WORKERS = os.cpu_count() or 1


@lru_cache(maxsize=1)
def thread_pool(pid: int) -> ThreadPoolExecutor:
    """Reuse workers in the calling process. Forked children need new threads."""
    return ThreadPoolExecutor(max_workers=WORKERS)
