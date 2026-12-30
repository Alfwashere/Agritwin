"""Keep pytest temporary files isolated across Windows user accounts."""
from pathlib import Path
from tempfile import TemporaryDirectory


def pytest_configure(config):
    if config.option.basetemp is not None:
        return  # Respect an explicit --basetemp.
    # Pytest clears its base directory, so only give it a fresh child.
    workspace = TemporaryDirectory(prefix=".pytest-run-", dir=config.rootpath)
    config.add_cleanup(workspace.cleanup)
    config.option.basetemp = str(Path(workspace.name) / "tmp")
    