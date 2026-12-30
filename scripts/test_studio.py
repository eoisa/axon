"""Ephemeral test instance. No network downloads or writes to the main workspace."""

import os
import tempfile
from pathlib import Path

import uvicorn

if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="axon-test-") as home:
        os.environ["AXON_HOME"] = home
        from axon import catalog, paths
        from axon.api import create_app

        app = create_app()
        model = os.getenv("AXON_TEST_MODEL")
        starter = next((paths.ROOT / ".axon/models").rglob("*0.5b-instruct-q4_k_m.gguf"), None)
        if not (model or starter):
            raise SystemExit("Install the starter with axon pull --wait or set AXON_TEST_MODEL")
        catalog.register(Path(model or starter))
        uvicorn.run(app, host="127.0.0.1", port=18791, access_log=False)
