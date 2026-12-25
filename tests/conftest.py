"""Use this clone even when the checkout directory is named bothayna."""
import importlib.util
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("brique1_nlp", root / "__init__.py")
package = importlib.util.module_from_spec(spec)
sys.modules["brique1_nlp"] = package
spec.loader.exec_module(package)
