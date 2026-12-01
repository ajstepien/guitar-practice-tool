"""PyInstaller entry point -- lives at the project root so the bundled app's
import path includes `beats`/`mixer`/`separation`/`ui` as top-level packages,
the same way `python -m ui.app` does when run from this directory.
"""
from ui.app import main

if __name__ == "__main__":
    main()
