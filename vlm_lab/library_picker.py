"""Run Tk on a separate main thread, outside the inference server."""
import json
import sys


def pick(kind):
    import tkinter as tk
    from tkinter import filedialog
    from .library import VIDEOS
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        root.update()
        if kind == "album":
            name = filedialog.askdirectory(parent=root, mustexist=True, title="添加相册 · 包含子文件夹里的照片")
            return [name] if name else []
        elif kind == "video":
            return list(filedialog.askopenfilenames(parent=root, title="添加一个或多个本地视频",
                        filetypes=[("视频文件", " ".join("*"+suffix for suffix in VIDEOS))]))
        raise ValueError
    finally:
        root.destroy()


if __name__ == "__main__":
    print(json.dumps(pick(sys.argv[1])))
