"""Execute the notebook with the invoking interpreter and archive its cell outputs."""
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

def main():
    notebook = nbformat.read("P13.ipynb", as_version=4)
    nbformat.validate(notebook)
    with TemporaryDirectory() as directory:
        spec = Path(directory) / "p13"
        spec.mkdir()
        (spec / "kernel.json").write_text(json.dumps(dict(
            argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            display_name="P13", language="python"
        )), encoding="utf8")
        manager = AsyncKernelManager(kernel_name="p13", kernel_spec_manager=KernelSpecManager(kernel_dirs=[directory]))
        try:
            NotebookClient(notebook, km=manager, timeout=None).execute()
            nbformat.write(notebook, "data/p13/P13-executed.ipynb")
        finally:
            if manager.has_kernel:
                asyncio.run(manager.shutdown_kernel(now=True))

if __name__ == "__main__":
    main()
