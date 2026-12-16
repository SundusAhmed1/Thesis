import sys
sys.path.insert(0, "/home/sahmed/pylibs")  # remove or adjust if not needed in your environment
import platform
from importlib import import_module

# Prints the Python version and the versions of the packages used in the thesis
# (for Table B2 in the appendix). No data is read.
PACKAGES = ["pandas", "numpy", "sklearn", "scipy", "gensim", "torch", "transformers", "matplotlib"]

print(f"Python {platform.python_version()}")
for name in PACKAGES:
    try:
        m = import_module(name)
        print(f"{name} {getattr(m, '__version__', 'unknown')}")
    except ImportError:
        print(f"{name} NOT INSTALLED")
