"""Optional real-GPU browser test. Run from the repository root."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading

ROOT = Path(__file__).resolve().parents[1]
if Path.cwd()!=ROOT:
    raise SystemExit("Run from the repository root")
sys.path.insert(0,str(ROOT))
from vlm_lab.studio import server
from vlm_lab.studio_io import sample


def main():
    (ROOT/"runs/studio-browser").mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as tmp, server(0) as srv:
        file = Path(tmp)/"wind.mp4"
        file.write_bytes(sample("video"))
        thread = threading.Thread(target=srv.serve_forever,daemon=True)
        thread.start()
        try:
            script="tests/chat_browser.cjs" if "--chat" in sys.argv else "tests/studio_browser.cjs"
            subprocess.run(["node",script,
                            f"http://127.0.0.1:{srv.server_port}/",str(file)],check=True)
        finally:
            srv.shutdown()
            thread.join(timeout=2)


if __name__=="__main__":
    main()
