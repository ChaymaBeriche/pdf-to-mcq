import importlib


def test_package_imports() -> None:
    module = importlib.import_module("mcqgen")

    assert module.__name__ == "mcqgen"
