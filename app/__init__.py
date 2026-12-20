"""Nisba API.

OpenBLAS allocates a work buffer for every CPU thread as soon as NumPy is imported: hundreds of
megabytes of address space on a laptop, for matrices that are at most 200 wide. One thread is as
fast here and keeps the process small enough for a 512 MB host. It has to be set before the first
import.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
