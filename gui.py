"""
gui.py — Desktop GUI for AI Super-Resolution
Run with:  python gui.py

Requires the same dependencies as superres.py:
    pip install -r requirements.txt
"""

import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from pathlib import Path
import queue

# ─── Dependency gate ─────────────────────────────────────────────────────────
try:
    import cv2
    import numpy as np
    from PIL import Image, ImageTk
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install",
                           "opencv-python", "Pillow", "numpy"])
    import cv2
    import numpy as np
    from PIL import Image, ImageTk

# Import core logic from superres.py (must live in same folder)
try:
    from superres import SuperResolver, SUPPORTED, save_image
except ImportError:
    sys.exit("[!] superres.py not found — make sure gui.py and superres.py are in the same folder.")


# ─── Palette ─────────────────────────────────────────────────────────────────

BG        = "#0e0e0f"
PANEL     = "#16171a"
BORDER    = "#2a2b2f"
ACCENT    = "#c8f060"      # electric lime
ACCENT2   = "#60d0f0"      # cyan hint
TEXT      = "#e8e8e8"
MUTED     = "#666870"
DANGER    = "#f06060"
BTN_H     = "#1e1f23"

FONT_MONO = ("JetBrains Mono", 9) if sys.platform != "darwin" else ("Menlo", 10)
FONT_BODY = ("Segoe UI", 10)      if sys.platform == "win32"  else ("Helvetica Neue", 11)
FONT_BIG  = ("Segoe UI", 13, "bold") if sys.platform == "win32" else ("Helvetica Neue", 14, "bold")


# ─── Custom widgets ───────────────────────────────────────────────────────────

class FlatButton(tk.Frame):
    """Minimal flat button with hover highlight."""
    def __init__(self, parent, text, command, accent=False, danger=False, **kw):
        super().__init__(parent, bg=PANEL, **kw)
        fg    = BG     if accent else (DANGER if danger else TEXT)
        bg    = ACCENT if accent else (BORDER if danger else BTN_H)
        hbg   = "#a8d040" if accent else ("#d04040" if danger else "#26272c")
        self._bg, self._hbg = bg, hbg
        self._lbl = tk.Label(self, text=text, bg=bg, fg=fg,
                             font=FONT_BODY, padx=16, pady=8, cursor="hand2")
        self._lbl.pack(fill="both", expand=True)
        self._cmd = command
        self._lbl.bind("<Button-1>", lambda e: self._cmd())
        self._lbl.bind("<Enter>",    lambda e: self._lbl.config(bg=self._hbg))
        self._lbl.bind("<Leave>",    lambda e: self._lbl.config(bg=self._bg))

    def set_state(self, enabled: bool):
        self._lbl.config(state="normal" if enabled else "disabled",
                         cursor="hand2" if enabled else "arrow")
        if not enabled:
            self._lbl.unbind("<Button-1>")
            self._lbl.unbind("<Enter>")
            self._lbl.unbind("<Leave>")
        else:
            self._lbl.bind("<Button-1>", lambda e: self._cmd())
            self._lbl.bind("<Enter>",    lambda e: self._lbl.config(bg=self._hbg))
            self._lbl.bind("<Leave>",    lambda e: self._lbl.config(bg=self._bg))


class LabeledSlider(tk.Frame):
    """Slider with inline live numeric readout."""
    def __init__(self, parent, label, from_, to, resolution, default, fmt="{:.1f}", **kw):
        super().__init__(parent, bg=PANEL, **kw)
        self._fmt = fmt
        tk.Label(self, text=label, bg=PANEL, fg=MUTED, font=FONT_BODY,
                 width=14, anchor="w").pack(side="left")
        self.var = tk.DoubleVar(value=default)
        self._val_lbl = tk.Label(self, text=fmt.format(default),
                                  bg=PANEL, fg=ACCENT, font=FONT_MONO, width=5)
        self._val_lbl.pack(side="right")
        s = tk.Scale(self, variable=self.var, from_=from_, to=to,
                     resolution=resolution, orient="horizontal",
                     bg=PANEL, fg=TEXT, troughcolor=BORDER,
                     activebackground=ACCENT, highlightthickness=0,
                     showvalue=False, bd=0, sliderlength=14,
                     command=lambda v: self._val_lbl.config(text=fmt.format(float(v))))
        s.pack(side="left", fill="x", expand=True, padx=6)

    def get(self): return self.var.get()


class ImageCanvas(tk.Frame):
    """Labeled image display pane with zoom-to-fit."""
    def __init__(self, parent, label, **kw):
        super().__init__(parent, bg=PANEL, bd=0, **kw)
        hdr = tk.Frame(self, bg=BORDER, height=1)
        hdr.pack(fill="x")
        tk.Label(self, text=label, bg=PANEL, fg=MUTED,
                 font=FONT_MONO, pady=4).pack()
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self._img_ref = None
        self.canvas.bind("<Configure>", self._on_resize)
        self._pending = None   # PIL image to display

    def show(self, pil_img: Image.Image):
        self._pending = pil_img
        self._render()

    def clear(self):
        self._pending = None
        self.canvas.delete("all")
        self._img_ref = None

    def _render(self):
        if self._pending is None: return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10: return
        img = self._pending.copy()
        img.thumbnail((cw, ch), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(cw//2, ch//2, anchor="center", image=tk_img)
        self._img_ref = tk_img   # prevent GC

    def _on_resize(self, event):
        self._render()


class LogBox(tk.Frame):
    """Scrolling monospaced log output."""
    def __init__(self, parent, **kw):
        super().__init__(parent, bg=PANEL, **kw)
        self.txt = tk.Text(self, bg=BG, fg=MUTED, font=FONT_MONO,
                            state="disabled", bd=0, padx=8, pady=6,
                            wrap="word", height=5, relief="flat",
                            insertbackground=ACCENT)
        sb = tk.Scrollbar(self, command=self.txt.yview, bg=PANEL,
                          troughcolor=BORDER, width=8, bd=0, relief="flat")
        self.txt.configure(yscrollcommand=sb.set)
        self.txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def append(self, msg: str, color: str = TEXT):
        self.txt.configure(state="normal")
        tag = f"c{color.replace('#','')}"
        self.txt.tag_configure(tag, foreground=color)
        self.txt.insert("end", msg + "\n", tag)
        self.txt.see("end")
        self.txt.configure(state="disabled")

    def clear(self):
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.configure(state="disabled")


# ─── Main application ─────────────────────────────────────────────────────────

class SuperResApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI Super-Resolution")
        self.configure(bg=BG)
        self.minsize(960, 620)
        self.geometry("1200x740")

        self._src_path: Path | None = None
        self._src_img_cv  = None    # original BGR numpy array
        self._out_img_cv  = None    # upscaled BGR numpy array
        self._resolver: SuperResolver | None = None
        self._q = queue.Queue()     # worker → UI thread bridge
        self._busy = False

        self._build_ui()
        self._poll_queue()

        # Apply ttk dark style
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TCombobox",
                         fieldbackground=BTN_H, background=BTN_H,
                         foreground=TEXT, selectbackground=BORDER,
                         arrowcolor=ACCENT)
        style.map("TCombobox",
                  fieldbackground=[("readonly", BTN_H)],
                  background=[("readonly", BTN_H)])

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Top bar ──────────────────────────────────────────────────────────
        topbar = tk.Frame(self, bg=PANEL, height=52)
        topbar.pack(fill="x")
        topbar.pack_propagate(False)

        tk.Label(topbar, text="⬡", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 20)).pack(side="left", padx=(18, 4), pady=10)
        tk.Label(topbar, text="SUPER  RES", bg=PANEL, fg=TEXT,
                 font=FONT_BIG).pack(side="left", pady=10)
        tk.Label(topbar, text="AI-powered pixel prediction",
                 bg=PANEL, fg=MUTED, font=FONT_MONO).pack(side="left", padx=18, pady=10)

        # ── Body: sidebar + previews ──────────────────────────────────────────
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        # Sidebar
        sidebar = tk.Frame(body, bg=PANEL, width=240)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        self._build_sidebar(sidebar)

        # Divider
        tk.Frame(body, bg=BORDER, width=1).pack(side="left", fill="y")

        # Preview area
        preview = tk.Frame(body, bg=BG)
        preview.pack(side="left", fill="both", expand=True)

        self._pane_orig = ImageCanvas(preview, label="ORIGINAL")
        self._pane_orig.pack(side="left", fill="both", expand=True)

        tk.Frame(preview, bg=BORDER, width=1).pack(side="left", fill="y")

        self._pane_out = ImageCanvas(preview, label="AI UPSCALED")
        self._pane_out.pack(side="left", fill="both", expand=True)

        # ── Log strip at bottom ───────────────────────────────────────────────
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        self._log = LogBox(self)
        self._log.pack(fill="x", padx=0, pady=0)

        self._log.append("Ready. Open an image to begin.", MUTED)

    def _build_sidebar(self, parent):
        pad = dict(padx=16)

        # ── File section ──────────────────────────────────────────────────────
        self._section(parent, "IMAGE")
        self._btn_open = FlatButton(parent, "📂  Open image…", self._open_file, accent=True)
        self._btn_open.pack(fill="x", **pad, pady=(0, 6))

        self._file_lbl = tk.Label(parent, text="No file selected",
                                   bg=PANEL, fg=MUTED, font=FONT_MONO,
                                   wraplength=200, justify="left", anchor="w")
        self._file_lbl.pack(fill="x", **pad, pady=(0, 12))

        # ── Settings section ──────────────────────────────────────────────────
        self._section(parent, "SETTINGS")

        tk.Label(parent, text="Scale factor", bg=PANEL, fg=MUTED,
                 font=FONT_BODY, anchor="w").pack(fill="x", **pad)
        self._scale_var = tk.IntVar(value=4)
        scale_row = tk.Frame(parent, bg=PANEL)
        scale_row.pack(fill="x", **pad, pady=(2, 10))
        for val, lbl in [(2, "2×"), (4, "4×")]:
            rb = tk.Radiobutton(scale_row, text=lbl, variable=self._scale_var,
                                value=val, bg=PANEL, fg=TEXT, selectcolor=BG,
                                activebackground=PANEL, activeforeground=ACCENT,
                                font=FONT_BODY, indicatoron=True)
            rb.pack(side="left", padx=(0, 16))

        self._denoise_slider = LabeledSlider(parent, "Denoise",
                                              from_=0.0, to=1.0, resolution=0.05,
                                              default=0.0, fmt="{:.2f}")
        self._denoise_slider.pack(fill="x", **pad, pady=(0, 8))

        self._tile_slider = LabeledSlider(parent, "Tile size (px)",
                                           from_=128, to=1024, resolution=64,
                                           default=512, fmt="{:.0f}")
        self._tile_slider.pack(fill="x", **pad, pady=(0, 16))

        # ── Actions section ───────────────────────────────────────────────────
        self._section(parent, "ACTIONS")

        self._btn_preview = FlatButton(parent, "▶  Preview upscale", self._run_preview)
        self._btn_preview.pack(fill="x", **pad, pady=(0, 6))

        self._btn_save = FlatButton(parent, "💾  Save result", self._save_result)
        self._btn_save.pack(fill="x", **pad, pady=(0, 6))

        # ── Progress bar ──────────────────────────────────────────────────────
        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", **pad, pady=(8, 6))
        self._progress = ttk.Progressbar(parent, mode="indeterminate",
                                          style="TProgressbar")
        self._progress.pack(fill="x", **pad, pady=(0, 6))

        self._status_lbl = tk.Label(parent, text="Idle", bg=PANEL, fg=MUTED,
                                     font=FONT_MONO, anchor="w")
        self._status_lbl.pack(fill="x", **pad, pady=(0, 0))

        # Spacer
        tk.Frame(parent, bg=PANEL).pack(fill="both", expand=True)

        # Info box at bottom
        info = tk.Frame(parent, bg=BG)
        info.pack(fill="x", padx=12, pady=12)
        tk.Label(info, text="Model weights auto-download\non first use (~64 MB)",
                 bg=BG, fg=MUTED, font=FONT_MONO, justify="left").pack(padx=8, pady=6)

    def _section(self, parent, title):
        f = tk.Frame(parent, bg=PANEL)
        f.pack(fill="x", padx=16, pady=(14, 4))
        tk.Label(f, text=title, bg=PANEL, fg=ACCENT,
                 font=FONT_MONO).pack(side="left")
        tk.Frame(f, bg=BORDER, height=1).pack(side="left", fill="x",
                                               expand=True, padx=(8, 0))

    # ── File open ─────────────────────────────────────────────────────────────

    def _open_file(self):
        if self._busy: return
        exts = " ".join(f"*{e}" for e in SUPPORTED)
        path = filedialog.askopenfilename(
            title="Open image",
            filetypes=[("Images", exts), ("All files", "*.*")]
        )
        if not path: return
        self._src_path = Path(path)
        self._out_img_cv = None
        self._pane_out.clear()

        # Load and display
        img_bgr = cv2.imread(str(self._src_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            messagebox.showerror("Error", "Could not read the image file.")
            return
        self._src_img_cv = img_bgr
        h, w = img_bgr.shape[:2]

        pil = self._bgr_to_pil(img_bgr)
        self._pane_orig.show(pil)
        self._file_lbl.config(text=self._src_path.name, fg=TEXT)
        self._set_status(f"{w}×{h} px", TEXT)
        self._log.append(f"Opened: {self._src_path.name}  ({w}×{h})", ACCENT2)

    # ── Preview / upscale (runs in background thread) ─────────────────────────

    def _run_preview(self):
        if self._busy: return
        if self._src_img_cv is None:
            messagebox.showinfo("No image", "Open an image first.")
            return
        self._start_busy("Running AI upscale…")
        params = dict(
            scale=self._scale_var.get(),
            denoise=self._denoise_slider.get(),
            tile=int(self._tile_slider.get()),
        )
        threading.Thread(target=self._upscale_worker, args=(params,),
                         daemon=True).start()

    def _upscale_worker(self, params):
        try:
            self._q.put(("log", f"Loading {params['scale']}× model…", MUTED))

            # Build or reuse resolver (cache by scale)
            if (self._resolver is None or
                    self._resolver.scale != params["scale"] or
                    self._resolver.tile != params["tile"]):
                self._resolver = SuperResolver(
                    scale=params["scale"],
                    denoise_strength=params["denoise"],
                    tile=params["tile"],
                )
            else:
                self._resolver.denoise_strength = params["denoise"]

            self._q.put(("log", "Processing image…", MUTED))
            out = self._resolver.upscale(self._src_img_cv.copy())
            oh, ow = out.shape[:2]
            self._q.put(("done", out, f"Output: {ow}×{oh} px  ({params['scale']}×)"))

        except Exception as e:
            self._q.put(("error", str(e)))

    # ── Save result ───────────────────────────────────────────────────────────

    def _save_result(self):
        if self._out_img_cv is None:
            messagebox.showinfo("Nothing to save", "Run a preview first.")
            return
        stem = self._src_path.stem
        ext  = self._src_path.suffix
        default_name = f"{stem}_x{self._scale_var.get()}{ext}"
        dest = filedialog.asksaveasfilename(
            title="Save upscaled image",
            initialfile=default_name,
            defaultextension=ext,
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"),
                       ("All files", "*.*")]
        )
        if not dest: return
        save_image(self._out_img_cv, Path(dest))
        self._log.append(f"Saved → {Path(dest).name}", ACCENT)
        self._set_status("Saved!", ACCENT)

    # ── Queue polling (main thread) ───────────────────────────────────────────

    def _poll_queue(self):
        try:
            while True:
                msg = self._q.get_nowait()
                kind = msg[0]
                if kind == "log":
                    _, text, color = msg
                    self._log.append(text, color)
                elif kind == "done":
                    _, out_cv, status_text = msg
                    self._out_img_cv = out_cv
                    pil = self._bgr_to_pil(out_cv)
                    self._pane_out.show(pil)
                    self._set_status(status_text, ACCENT)
                    self._log.append(f"✓ {status_text}", ACCENT)
                    self._stop_busy()
                elif kind == "error":
                    _, err = msg
                    self._log.append(f"Error: {err}", DANGER)
                    self._set_status("Error — see log", DANGER)
                    self._stop_busy()
        except queue.Empty:
            pass
        self.after(80, self._poll_queue)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def _start_busy(self, msg: str):
        self._busy = True
        self._progress.start(12)
        self._set_status(msg, MUTED)
        self._log.append(msg, MUTED)

    def _stop_busy(self):
        self._busy = False
        self._progress.stop()

    def _set_status(self, text: str, color: str = MUTED):
        self._status_lbl.config(text=text, fg=color)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = SuperResApp()
    app.mainloop()
