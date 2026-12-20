"""Check that every project dependency imports, and that torch is still a CUDA 12.6 build."""

import importlib
import sys
from importlib.metadata import version

# (distribution name, import name) pairs, grouped as in pyproject.toml.
PACKAGES = {
    "main": [
        ("transformers", "transformers"),
        ("sentencepiece", "sentencepiece"),
        ("spacy", "spacy"),
        ("sentence-transformers", "sentence_transformers"),
        ("scikit-learn", "sklearn"),
        ("numpy", "numpy"),
        ("pymupdf", "pymupdf"),
        ("nltk", "nltk"),
        ("streamlit", "streamlit"),
    ],
    "train": [
        ("datasets", "datasets"),
        ("evaluate", "evaluate"),
        ("accelerate", "accelerate"),
        ("sacrebleu", "sacrebleu"),
        ("rouge-score", "rouge_score"),
        ("tensorboard", "tensorboard"),
    ],
}


def check_package(dist_name: str, import_name: str) -> tuple[str, str | None]:
    """Import a package and return its version and an error message, if any."""
    try:
        importlib.import_module(import_name)
        return version(dist_name), None
    except Exception as exc:  # A broken package can raise anything on import.
        return "FAILED", f"{dist_name}: {type(exc).__name__}: {exc}"


def check_torch() -> list[str]:
    """Print torch's CUDA status and return any problems found."""
    try:
        import torch
    except Exception as exc:
        return [f"torch: {type(exc).__name__}: {exc}"]

    cuda_available = torch.cuda.is_available()
    print(f"\ntorch version:  {torch.__version__}")
    print(f"CUDA available: {cuda_available}")

    errors = []
    if not torch.__version__.endswith("+cu126"):
        errors.append(f"torch: expected a +cu126 build, found {torch.__version__}")
    if not cuda_available:
        errors.append("torch: CUDA is not available")
    return errors


def main() -> None:
    errors = []
    name_width = max(len(name) for group in PACKAGES.values() for name, _ in group)

    print(f"{'Package':<{name_width}}  {'Group':<5}  Version")
    print(f"{'-' * name_width}  {'-' * 5}  {'-' * 10}")
    for group, packages in PACKAGES.items():
        for dist_name, import_name in packages:
            package_version, error = check_package(dist_name, import_name)
            print(f"{dist_name:<{name_width}}  {group:<5}  {package_version}")
            if error:
                errors.append(error)

    errors += check_torch()
    if errors:
        sys.exit("\nERROR:\n" + "\n".join(f"  - {error}" for error in errors))
    print("\nAll dependencies OK.")


if __name__ == "__main__":
    main()
