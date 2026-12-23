"""Bilingual dashboard desktop application for the fuzzy CPU scheduler."""
from __future__ import annotations

import json
import base64
import csv
import math
import os
import re
import zipfile
import ctypes
from xml.etree import ElementTree as ET
from pathlib import Path
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from ann_model import train_ann, save_ann, load_ann
from config import ANNConfig, OptimizationConfig, MANUAL_GENES
from fuzzy_scheduler import FuzzyController, Process, metrics, sample_processes, schedule
from optimization import optimize_all, save_results, load_results
from visualization import gantt_figure, membership_figure, surface_figure

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
OPT_PATH = ARTIFACTS / "optimization.json"
ANN_PATH = ARTIFACTS / "ann_model.json"
SETTINGS_PATH = ROOT / "app_settings.json"
ICON_PATH = ROOT / "fuzzy_cpu_scheduler.ico"


def _xlsx_rows(path: str | Path) -> list[list[str]]:
    """Read the first worksheet of an xlsx workbook with Python's standard library."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
          "rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
          "pkg": "http://schemas.openxmlformats.org/package/2006/relationships"}
    with zipfile.ZipFile(path) as book:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in book.namelist():
            root = ET.fromstring(book.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in item.findall(".//main:t", ns)) for item in root.findall("main:si", ns)]
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        first_sheet = workbook.find("main:sheets/main:sheet", ns)
        if first_sheet is None:
            raise ValueError("The workbook has no worksheets.")
        rel_id = first_sheet.attrib.get(f"{{{ns['rel']}}}id")
        rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        rel = next((r for r in rels.findall("pkg:Relationship", ns) if r.attrib.get("Id") == rel_id), None)
        if rel is None:
            raise ValueError("Could not find the first worksheet in the workbook.")
        target = rel.attrib["Target"].lstrip("/")
        sheet_path = target if target.startswith("xl/") else str(Path("xl") / target)
        sheet = ET.fromstring(book.read(sheet_path.replace("\\", "/")))
        rows = []
        for row in sheet.findall(".//main:sheetData/main:row", ns):
            cells: dict[int, str] = {}
            for cell in row.findall("main:c", ns):
                ref = cell.attrib.get("r", "A1")
                letters = re.match(r"[A-Z]+", ref.upper())
                col = 0
                if letters:
                    for char in letters.group(0): col = col * 26 + ord(char) - 64
                    col -= 1
                value_node = cell.find("main:v", ns)
                if cell.attrib.get("t") == "inlineStr":
                    value = "".join(n.text or "" for n in cell.findall(".//main:t", ns))
                elif value_node is None:
                    value = ""
                elif cell.attrib.get("t") == "s":
                    value = shared[int(value_node.text)]
                else:
                    value = value_node.text or ""
                cells[col] = value
            if cells:
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
        return rows


def load_process_dataset(path: str | Path) -> list[Process]:
    """Load process rows from CSV or the first sheet in an XLSX file."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            sample = stream.read(4096); stream.seek(0)
            try: dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            except csv.Error: dialect = csv.excel
            rows = list(csv.reader(stream, dialect))
    elif path.suffix.lower() == ".xlsx":
        rows = _xlsx_rows(path)
    else:
        raise ValueError("Choose a CSV or XLSX file.")
    rows = [row for row in rows if any(str(value).strip() for value in row)]
    if len(rows) < 2:
        raise ValueError("The dataset needs a header row and at least one process.")

    def normalize(value: str) -> str:
        return re.sub(r"[\s_\-./]+", "", str(value).strip().lower())

    headers = [normalize(value) for value in rows[0]]
    aliases = {
        "pid": {"pid", "id", "process", "processid", "العملية", "معرفالعملية", "رقمالعملية"},
        "arrival": {"arrival", "arrivaltime", "arrivalms", "وقتالوصول", "زمنالوصول", "الوصول"},
        "burst": {"burst", "bursttime", "execution", "executiontime", "cputime", "مدةالتنفيذ", "زمنالتنفيذ", "التنفيذ"},
    }
    positions = {key: next((i for i, h in enumerate(headers) if h in names), None) for key, names in aliases.items()}
    if positions["arrival"] is None or positions["burst"] is None:
        raise ValueError("Required columns: Arrival Time and Burst Time. PID/Process ID is optional.")
    processes = []
    for row_no, row in enumerate(rows[1:], start=2):
        try:
            arrival_float = float(row[positions["arrival"]])
            burst_float = float(row[positions["burst"]])
            if not math.isfinite(arrival_float) or not math.isfinite(burst_float): raise ValueError
            if arrival_float < 0 or burst_float <= 0 or not arrival_float.is_integer() or not burst_float.is_integer(): raise ValueError
            pid_index = positions["pid"]
            pid = str(row[pid_index]).strip() if pid_index is not None and pid_index < len(row) else ""
            processes.append(Process(pid or f"P{len(processes) + 1}", int(arrival_float), int(burst_float)))
        except (ValueError, IndexError, TypeError):
            if all(i >= len(row) or not str(row[i]).strip() for i in (positions["arrival"], positions["burst"])):
                continue
            raise ValueError(f"Invalid arrival/burst value at row {row_no}.")
    if not processes:
        raise ValueError("No valid process rows were found.")
    return processes

TEXT = {
    "ar": {
        "window": "لوحة جدولة المعالج الذكية", "title": "لوحة جدولة المعالج", "subtitle": "نظام ضبابي • تحسين ذكي • شبكة عصبية",
        "overview": "نظرة عامة", "dashboard": "لوحة المعلومات", "processes": "توليد عمليات جديدة", "manual": "المتحكم الضبابي",
        "optimize": "تحسين الإعدادات", "train": "تدريب الشبكة العصبية", "analytics": "الرسوم والتحليلات", "about": "حول النظام",
        "language": "اللغة", "policy": "سياسة الجدولة", "run": "تشغيل", "manual_policy": "المتحكم اليدوي",
        "optimized": "المتحكم المحسّن", "ann_policy": "الشبكة العصبية ANN", "fcfs": "FCFS", "sjf": "SJF",
        "new": "توليد عمليات جديدة", "runs": "التشغيلات لكل خوارزمية", "evals": "التقييمات لكل تشغيل",
        "waiting": "متوسط الانتظار", "turnaround": "متوسط زمن الدوران", "max_wait": "أقصى زمن انتظار", "ms": "مللي ثانية",
        "schedule": "ترتيب التنفيذ (Gantt)", "process": "العملية", "arrival": "الوصول", "burst": "التنفيذ",
        "start": "البداية", "finish": "النهاية", "wait": "الانتظار", "turn": "الدوران", "priority": "سطح الأولوية",
        "membership": "دوال العضوية", "status_ready": "جاهز — اختر سياسة ثم شغّل المجدول.",
        "generated": "تم إنشاء مجموعة عمليات جديدة.", "manual_result": "نتيجة المتحكم اليدوي", "optimized_result": "نتيجة المتحكم المحسّن",
        "ann_result": "نتيجة الشبكة العصبية", "train_first": "درّب الشبكة العصبية أولاً.", "invalid": "إعدادات غير صالحة",
        "invalid_detail": "أدخل عدد تشغيلات موجبًا و30 تقييمًا على الأقل.", "optimizing": "يجري تحسين النظام… قد يستغرق بضع دقائق.",
        "training": "يجري تدريب الشبكة العصبية…", "opt_done": "اكتمل التحسين وحُفظت النتائج.",
        "train_done": "اكتمل تدريب ANN وحُفظ النموذج.", "error": "حدث خطأ", "about_text":
        "Task 1 — المتحكم الضبابي\nمدخلان: Burst Time وWaiting Time. يطبق متحكم Mamdani تسع قواعد ويحسب الأولوية بمركز الثقل. المجدول غير استباقي.\n\n"
        "Task 2 — التحسين\nتحسّن خوارزميات GA وPSO وACO أربعة عشر معاملًا لدوال العضوية. دالة الهدف: متوسط الانتظار + 0.25 × أقصى انتظار.\n\n"
        "Task 3 — الشبكة العصبية\nتتدرب MLPRegressor على مخرجات أفضل متحكم ضبابي محسّن، ثم تُقارن داخل المجدول.\n\n"
        "هذه محاكاة تعليمية ولا تتحكم بجدولة نظام التشغيل الحقيقي.",
        "best": "أفضل خوارزمية", "fitness": "قيمة الملاءمة", "order": "ترتيب العمليات", "optimization_progress": "{name}: تشغيل {run}/{total} — الملاءمة {score:.2f} — {seconds:.1f}s",
        "ann_metrics": "ANN: RMSE اختبار={rmse:.3f} | R²={r2:.4f} | أقصى خطأ={error:.2f}",
        "upload": "Upload Datasets", "dataset_loaded": "تم تحميل {count} عملية من {name}.",
        "dataset_help": "الأعمدة المطلوبة: Arrival Time وBurst Time. عمود PID اختياري.", "dataset_error": "تعذر تحميل البيانات",
        "optimization_required": "لا توجد نتائج تحسين محفوظة. هل تريد تشغيل GA وPSO وACO الآن؟",
        "optimization_complete": "اكتمل التحسين. الأفضل: {name} | الملاءمة: {fitness:.2f} | انتظار الاختبار: اليدوي {manual:.1f} ms، المحسّن {optimized:.1f} ms",
    },
    "en": {
        "window": "Smart CPU Scheduling Dashboard", "title": "CPU SCHEDULING DASHBOARD", "subtitle": "FUZZY SYSTEM  •  METAHEURISTIC OPTIMIZATION  •  NEURAL NETWORK",
        "overview": "OVERVIEW", "dashboard": "Dashboard", "processes": "Generate New Processes", "manual": "Fuzzy Controller",
        "optimize": "Optimize Parameters", "train": "Train Neural Network", "analytics": "Charts & Analytics", "about": "About",
        "language": "Language", "policy": "Scheduling policy", "run": "Run", "manual_policy": "Manual fuzzy",
        "optimized": "Optimized fuzzy", "ann_policy": "ANN controller", "fcfs": "FCFS", "sjf": "SJF",
        "new": "Generate new workload", "runs": "Runs per algorithm", "evals": "Evaluations per run",
        "waiting": "Average waiting", "turnaround": "Average turnaround time", "max_wait": "Maximum waiting time", "ms": "ms",
        "schedule": "EXECUTION TIMELINE (GANTT)", "process": "Process", "arrival": "Arrival", "burst": "Burst",
        "start": "Start", "finish": "Finish", "wait": "Waiting", "turn": "Turnaround", "priority": "Priority surface",
        "membership": "Membership functions", "status_ready": "Ready — choose a policy and run the scheduler.",
        "generated": "Generated a new process set.", "manual_result": "Manual fuzzy result", "optimized_result": "Optimized fuzzy result",
        "ann_result": "ANN result", "train_first": "Train the neural network first.", "invalid": "Invalid settings",
        "invalid_detail": "Enter at least one run and 30 evaluations.", "optimizing": "Optimizing the controller… this can take a few minutes.",
        "training": "Training the neural network…", "opt_done": "Optimization complete. Results saved.",
        "train_done": "ANN training complete. Model saved.", "error": "Error", "about_text":
        "Task 1 — Fuzzy controller\nBurst Time and Waiting Time are evaluated by nine Mamdani rules; the output priority uses centroid defuzzification. Scheduling is non-preemptive.\n\n"
        "Task 2 — Optimization\nGA, PSO, and ACO tune fourteen input membership parameters. Fitness = average waiting + 0.25 × maximum waiting.\n\n"
        "Task 3 — Neural network\nAn MLPRegressor learns the outputs of the best optimized fuzzy controller and is evaluated inside the scheduler.\n\n"
        "This is an educational simulation. It does not control the operating system scheduler.",
        "best": "Best algorithm", "fitness": "Fitness", "order": "Execution order", "optimization_progress": "{name}: run {run}/{total} — fitness {score:.2f} — {seconds:.1f}s",
        "ann_metrics": "ANN: test RMSE={rmse:.3f} | R²={r2:.4f} | max error={error:.2f}",
        "upload": "Upload Datasets", "dataset_loaded": "Loaded {count} processes from {name}.",
        "dataset_help": "Required columns: Arrival Time and Burst Time. PID is optional.", "dataset_error": "Could not load dataset",
        "optimization_required": "No saved optimization results were found. Run GA, PSO, and ACO now?",
        "optimization_complete": "Optimization complete. Best: {name} | fitness: {fitness:.2f} | test waiting: manual {manual:.1f} ms, optimized {optimized:.1f} ms",
    },
}


class SchedulerApp(tk.Tk):
    BG = "#201d22"
    SIDEBAR = "#6844b7"
    SIDEBAR_DARK = "#51339a"
    CARD = "#ffffff"
    MUTED = "#a5a5aa"
    COLORS = ("#9958dc", "#ff9c42", "#16b99a")

    def __init__(self):
        self._set_app_identity()
        super().__init__()
        self.results = load_results(OPT_PATH) if OPT_PATH.exists() else None
        self.ann = load_ann(ANN_PATH) if ANN_PATH.exists() else None
        self.controller = FuzzyController.manual()
        self.processes = sample_processes()
        self.dataset_path = None
        self.lang = self._load_language()
        self.policy_mode = "optimized"
        self.runs_value, self.evals_value = 3, 1200
        self.status = tk.StringVar()
        self._cached_controller = None
        self._cached_genes = None
        self._cached_priority_table = None
        self._membership_cache_key = None
        self._analytics_cache_key = None
        self._ann_table = None
        self._last_log = []
        self._last_title = self.t("manual_result")
        self._style()
        self._build_ui()
        # Show the window first; build Matplotlib figures after the first paint.
        self.after(80, self._refresh_dashboard)

    @staticmethod
    def _set_app_identity():
        """Give Windows a stable taskbar identity distinct from pythonw.exe."""
        if os.name != "nt":
            return
        try:
            setter = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
            setter.argtypes = [ctypes.c_wchar_p]
            setter.restype = ctypes.c_long
            setter("FuzzyCpuScheduler.Desktop")
        except (AttributeError, OSError):
            pass

    def t(self, key: str) -> str:
        return TEXT[self.lang].get(key, key)

    def _load_language(self) -> str:
        try:
            lang = json.loads(SETTINGS_PATH.read_text(encoding="utf-8")).get("language", "ar")
            return lang if lang in TEXT else "ar"
        except (OSError, ValueError, TypeError):
            return "ar"

    def _save_language(self):
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps({"language": self.lang}, ensure_ascii=False, indent=2), encoding="utf-8")

    def _style(self):
        self.configure(bg=self.BG)
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=self.BG)
        style.configure("TLabel", background=self.BG, foreground="#eeeeF2", font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=self.BG, foreground=self.MUTED, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=self.BG, foreground="white", font=("Segoe UI", 18, "bold"))
        style.configure("TButton", font=("Segoe UI", 9, "bold"), padding=(9, 7), background="#38343b", foreground="white", borderwidth=0)
        style.map("TButton", background=[("active", "#514858"), ("disabled", "#514858")])
        style.configure("Accent.TButton", background="#9a59de", foreground="white")
        style.map("Accent.TButton", background=[("active", "#ae75e7")])
        style.configure("Purple.TButton", background=self.SIDEBAR_DARK, foreground="white", anchor="w", padding=(12, 10))
        style.map("Purple.TButton", background=[("active", "#7c5bc2")])
        style.configure("TCombobox", padding=5, fieldbackground="white", foreground="#242128")
        style.configure("Treeview", background="#ffffff", fieldbackground="#ffffff", foreground="#25232a", rowheight=29, borderwidth=0)
        style.configure("Treeview.Heading", background="#f0eff2", foreground="#4a4650", font=("Segoe UI", 9, "bold"), padding=7)
        style.map("Treeview", background=[("selected", "#e6d9f8")], foreground=[("selected", "#28212f")])
        style.configure("TNotebook", background=self.BG, borderwidth=0)
        style.configure("TNotebook.Tab", background="#38343b", foreground="white", padding=(12, 8))
        style.map("TNotebook.Tab", background=[("selected", self.SIDEBAR)], foreground=[("selected", "white")])
        style.configure("Horizontal.TProgressbar", troughcolor="#39353b", background="#16b99a")

    def _build_ui(self):
        self.title(self.t("window"))
        try:
            self.iconbitmap(str(ICON_PATH))
            icon_data = base64.b64encode(ICON_PATH.read_bytes()[22:]).decode("ascii")
            self._app_icon = tk.PhotoImage(data=icon_data)
            self.iconphoto(True, self._app_icon)
            if os.name == "nt":
                self.after(0, self._apply_windows_window_icon)
        except (OSError, tk.TclError):
            self._app_icon = None
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1500, max(1080, screen_w - 50))}x{min(850, max(650, screen_h - 90))}")
        self.minsize(1020, 650)
        self.columnconfigure(0, weight=0); self.columnconfigure(1, weight=1); self.rowconfigure(0, weight=1)
        self._build_sidebar()
        self.main = tk.Frame(self, bg=self.BG, padx=24, pady=18)
        self.main.grid(row=0, column=1, sticky="nsew")
        self.main.columnconfigure(0, weight=1); self.main.rowconfigure(2, weight=1)
        self._build_topbar()
        self._build_kpis()
        self._build_content()
        self.status_label = tk.Label(self.main, textvariable=self.status, bg="#171519", fg="#d8d4db", anchor="w", padx=12, pady=7, font=("Segoe UI", 9))
        self.status_label.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        self.status.set(self.t("status_ready"))

    def _apply_windows_window_icon(self):
        """Set WM_SETICON so the taskbar button uses the same ICO as the launcher."""
        if os.name != "nt" or not ICON_PATH.exists():
            return
        try:
            load_image = ctypes.windll.user32.LoadImageW
            load_image.restype = ctypes.c_void_p
            load_image.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_uint]
            hicon = load_image(None, str(ICON_PATH), 1, 0, 0, 0x10 | 0x40)
            if not hicon:
                return
            send_message = ctypes.windll.user32.SendMessageW
            send_message.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
            send_message.restype = ctypes.c_void_p
            hwnd = ctypes.c_void_p(self.winfo_id())
            send_message(hwnd, 0x80, ctypes.c_void_p(0), ctypes.c_void_p(hicon))
            send_message(hwnd, 0x80, ctypes.c_void_p(1), ctypes.c_void_p(hicon))
            self._windows_hicon = hicon
        except (AttributeError, OSError, TypeError, ValueError):
            pass

    def _build_sidebar(self):
        side = tk.Frame(self, bg=self.SIDEBAR, width=248, padx=20, pady=24)
        side.grid(row=0, column=0, sticky="nsw"); side.grid_propagate(False)
        tk.Label(side, text="◉", font=("Segoe UI Symbol", 28), fg="white", bg=self.SIDEBAR).pack(anchor="w", pady=(4, 0))
        tk.Label(side, text="FUZZY CPU", font=("Segoe UI", 17, "bold"), fg="white", bg=self.SIDEBAR).pack(anchor="w")
        tk.Label(side, text="SCHEDULER LAB", font=("Segoe UI", 9, "bold"), fg="#e3d4ff", bg=self.SIDEBAR).pack(anchor="w", pady=(0, 26))
        links = [("▦", "dashboard", self.show_dashboard), ("▤", "processes", self.new_processes),
                 ("◎", "manual", lambda: self.run_schedule("manual")), ("✦", "optimize", self.start_optimization),
                 ("▥", "train", self.start_training), ("▧", "analytics", self.show_analytics), ("ⓘ", "about", self.show_about)]
        for icon, key, command in links:
            ttk.Button(side, text=f"{icon}    {self.t(key)}", style="Purple.TButton", command=command).pack(fill="x", pady=4)
        tk.Frame(side, bg="#9274cb", height=1).pack(fill="x", pady=18)
        tk.Label(side, text=self.t("policy"), fg="#e7dcfa", bg=self.SIDEBAR, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(3, 6))
        choices = [("fcfs", "FCFS"), ("sjf", "SJF"), ("manual", self.t("manual_policy")),
                   ("optimized", self.t("optimized")), ("ann", self.t("ann_policy"))]
        labels = [label for _, label in choices]
        self.policy_var = tk.StringVar(value=dict(choices).get(self.policy_mode, labels[3]))
        self.policy_map = {label: key for key, label in choices}
        ttk.Combobox(side, textvariable=self.policy_var, values=labels, state="readonly", width=22).pack(fill="x", pady=(0, 7))
        ttk.Button(side, text=self.t("run"), style="Accent.TButton", command=self.run_selected).pack(fill="x")
        tk.Frame(side, bg="#9274cb", height=1).pack(fill="x", pady=16)
        self.runs_var = tk.IntVar(value=self.runs_value); self.evals_var = tk.IntVar(value=self.evals_value)
        for label, var in ((self.t("runs"), self.runs_var), (self.t("evals"), self.evals_var)):
            tk.Label(side, text=label, fg="#e7dcfa", bg=self.SIDEBAR, font=("Segoe UI", 9)).pack(anchor="w", pady=(4, 3))
            ttk.Spinbox(side, from_=1 if var is self.runs_var else 30, to=10000, textvariable=var, width=10).pack(anchor="w")
        tk.Label(side, text="AI312  •  FUZZY / GA / PSO / ACO / ANN", fg="#e3d4ff", bg=self.SIDEBAR, font=("Segoe UI", 8)).pack(side="bottom", anchor="w")

    def _build_topbar(self):
        bar = tk.Frame(self.main, bg=self.BG)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 17)); bar.columnconfigure(1, weight=1)
        tk.Label(bar, text=self.t("title"), font=("Segoe UI", 19, "bold"), fg="white", bg=self.BG).grid(row=0, column=0, sticky="w")
        tk.Label(bar, text=self.t("subtitle"), font=("Segoe UI", 8, "bold"), fg="#aaa4af", bg=self.BG).grid(row=1, column=0, sticky="w", pady=(3, 0))
        ttk.Button(bar, text=self.t("upload"), command=self.upload_dataset).grid(row=0, column=1, rowspan=2, sticky="e", padx=(10, 8))
        ttk.Button(bar, text=self.t("run"), style="Accent.TButton", command=self.run_selected).grid(row=0, column=2, rowspan=2, padx=5)
        language_frame = tk.Frame(bar, bg=self.BG)
        language_frame.grid(row=0, column=3, rowspan=2, padx=(16, 0), sticky="e")
        tk.Label(language_frame, text="🌐", fg="white", bg=self.BG, font=("Segoe UI Emoji", 12)).pack(side="left", padx=5)
        self.language_var = tk.StringVar(value="العربية" if self.lang == "ar" else "English")
        combo = ttk.Combobox(language_frame, textvariable=self.language_var, values=["العربية", "English"], state="readonly", width=11)
        combo.pack(side="left"); combo.bind("<<ComboboxSelected>>", self._change_language)

    def _card(self, parent, title, value="—", subtitle="", color="#ffffff", accent="#9a59de"):
        card = tk.Frame(parent, bg=color, padx=16, pady=13, highlightthickness=1, highlightbackground="#e7e4eb")
        tk.Label(card, text=title, bg=color, fg="#77727c", font=("Segoe UI", 9, "bold"), anchor="w", justify="left", wraplength=300).pack(anchor="w", fill="x")
        value_label = tk.Label(card, text=value, bg=color, fg="#25212a", font=("Segoe UI", 18, "bold"), anchor="w"); value_label.pack(anchor="w", pady=(7, 0))
        tk.Label(card, text=subtitle, bg=color, fg=accent, font=("Segoe UI", 8, "bold"), anchor="w").pack(anchor="w", pady=(3, 0))
        return card, value_label

    def _build_kpis(self):
        row = tk.Frame(self.main, bg=self.BG); row.grid(row=1, column=0, sticky="ew", pady=(0, 16))
        for i in range(3): row.columnconfigure(i, weight=1, uniform="kpi")
        self.kpi_labels = {}
        for i, key in enumerate(("waiting", "turnaround", "max_wait")):
            card, number = self._card(row, self.t(key), "—", self.t("ms"), "#ffffff", self.COLORS[i])
            card.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 8, 8 if i < 2 else 0))
            self.kpi_labels[key] = number

    def _build_content(self):
        self.content = ttk.Notebook(self.main)
        self.content.grid(row=2, column=0, sticky="nsew")
        self.dashboard_page = tk.Frame(self.content, bg=self.BG, padx=4, pady=5)
        self.analytics_page = tk.Frame(self.content, bg=self.BG, padx=4, pady=5)
        self.about_page = tk.Frame(self.content, bg=self.BG, padx=4, pady=5)
        self.content.add(self.dashboard_page, text=self.t("overview"))
        self.content.add(self.analytics_page, text=self.t("analytics"))
        self.content.add(self.about_page, text=self.t("about"))
        self._build_dashboard_page(); self._build_analytics_page(); self._build_about_page()

    def _build_dashboard_page(self):
        page = self.dashboard_page
        page.columnconfigure(0, weight=3); page.columnconfigure(1, weight=2); page.rowconfigure(0, weight=1)
        timeline = tk.Frame(page, bg="#ffffff", padx=12, pady=10)
        timeline.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=4)
        tk.Label(timeline, text=self.t("schedule"), bg="white", fg="#37323b", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(2, 9))
        columns = ("pid", "arrival", "burst", "start", "finish", "waiting", "turnaround")
        self.tree = ttk.Treeview(timeline, columns=columns, show="headings", height=11)
        for col, key, width in zip(columns, ("process", "arrival", "burst", "start", "finish", "wait", "turn"), (88, 75, 75, 75, 75, 82, 82)):
            self.tree.heading(col, text=self.t(key)); self.tree.column(col, anchor="center", width=width)
        table_frame = tk.Frame(timeline, bg="white")
        table_frame.pack(fill="both", expand=True)
        scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        right = tk.Frame(page, bg=self.BG); right.grid(row=0, column=1, rowspan=2, sticky="nsew")
        right.rowconfigure(1, weight=1); right.columnconfigure(0, weight=1)
        tk.Label(right, text=self.t("membership"), bg="#ffffff", fg="#37323b", font=("Segoe UI", 10, "bold"), padx=12, pady=10).grid(row=0, column=0, sticky="ew", pady=(4, 8))
        self.membership_host = tk.Frame(right, bg="white"); self.membership_host.grid(row=1, column=0, sticky="nsew", pady=(0, 4))

    def _build_analytics_page(self):
        page = self.analytics_page; page.columnconfigure(0, weight=1); page.columnconfigure(1, weight=1); page.rowconfigure(0, weight=1)
        self.analytics_left = tk.Frame(page, bg="white", padx=12, pady=10); self.analytics_left.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        self.analytics_right = tk.Frame(page, bg="white", padx=12, pady=10); self.analytics_right.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        tk.Label(self.analytics_left, text=self.t("schedule"), bg="white", fg="#37323b", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.analytics_text = tk.Label(self.analytics_left, text="", justify="left", anchor="nw", bg="white", fg="#29252d", font=("Segoe UI", 11), wraplength=470); self.analytics_text.pack(fill="x", pady=(8, 0))
        self.gantt_host = tk.Frame(self.analytics_left, bg="white"); self.gantt_host.pack(fill="both", expand=True, pady=(5, 0))
        tk.Label(self.analytics_right, text=self.t("priority"), bg="white", fg="#37323b", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.analytics_plot = tk.Frame(self.analytics_right, bg="white"); self.analytics_plot.pack(fill="both", expand=True)

    def _build_about_page(self):
        self.about_text = tk.Label(self.about_page, text=self.t("about_text"), justify="left", anchor="nw", wraplength=850,
                                   bg="#ffffff", fg="#28242c", padx=24, pady=24, font=("Segoe UI", 12))
        self.about_text.pack(fill="both", expand=True, padx=8, pady=8)

    def _change_language(self, _event=None):
        current_page = self.content.index(self.content.select())
        self.policy_mode = self.policy_map.get(self.policy_var.get(), self.policy_mode)
        self.runs_value = int(self.runs_var.get())
        self.evals_value = int(self.evals_var.get())
        self.lang = "ar" if self.language_var.get() == "العربية" else "en"
        self._save_language()
        for child in self.winfo_children():
            child.destroy()
        self._style()
        self._membership_cache_key = None
        self._analytics_cache_key = None
        self._build_ui()
        self._refresh_dashboard()
        self.run_schedule(self.policy_mode)
        if current_page == 1:
            self.show_analytics()
        elif current_page == 2:
            self.show_about()

    def _optimized_controller(self):
        if not self.results: return self.controller
        best = min(self.results["best"], key=lambda name: self.results["best"][name]["train_fitness"])
        genes = np.array(self.results["best"][best]["genes"])
        key = tuple(genes.tolist())
        if self._cached_controller is None or key != self._cached_genes:
            self._cached_controller = FuzzyController(genes, 1001)
            self._cached_genes = key
            self._cached_priority_table = None
        return self._cached_controller

    def _optimized_priority_table(self):
        if self._cached_priority_table is None:
            self._cached_priority_table = self._optimized_controller().priority_table()
        return self._cached_priority_table

    def new_processes(self):
        self.processes = sample_processes(seed=int(np.random.default_rng().integers(0, 1_000_000)))
        self.dataset_path = None
        self.run_selected(); self._analytics_cache_key = None
        self.status.set(self.t("generated"))

    def upload_dataset(self):
        path = filedialog.askopenfilename(parent=self, title=self.t("upload"),
            filetypes=[("Dataset files", "*.csv *.xlsx"), ("CSV files", "*.csv"), ("Excel workbook", "*.xlsx")])
        if not path:
            return
        try:
            processes = load_process_dataset(path)
        except (OSError, ValueError, zipfile.BadZipFile, ET.ParseError, KeyError, IndexError) as exc:
            messagebox.showerror(self.t("dataset_error"), f"{exc}\n\n{self.t('dataset_help')}", parent=self)
            return
        self.processes = processes
        self.dataset_path = Path(path)
        self.run_selected()
        self._analytics_cache_key = None
        self.status.set(self.t("dataset_loaded").format(count=len(processes), name=self.dataset_path.name))

    def run_selected(self):
        mode = self.policy_map.get(self.policy_var.get(), self.policy_mode)
        self.policy_mode = mode
        self.run_schedule(mode)

    def run_schedule(self, mode: str):
        self.policy_mode = mode
        if mode == "manual": title, ctl, table = self.t("manual_result"), FuzzyController.manual(), None
        elif mode == "fcfs": title, ctl, table = "FCFS", None, None
        elif mode == "sjf": title, ctl, table = "SJF", None, None
        elif mode == "ann":
            if not self.ann: messagebox.showinfo("ANN", self.t("train_first")); return
            title, ctl, table = self.t("ann_result"), None, self.ann.priority_table()
        elif mode == "optimized":
            if not self.results or not self.results.get("best"):
                if messagebox.askyesno(self.t("optimized"), self.t("optimization_required"), parent=self):
                    self.start_optimization()
                else:
                    self.policy_mode = "manual"
                    manual_label = next((label for label, value in self.policy_map.items() if value == "manual"), self.t("manual_policy"))
                    self.policy_var.set(manual_label)
                return
            title, ctl, table = self.t("optimized_result"), None, self._optimized_priority_table()
        else: title, ctl, table = self.t("optimized_result"), self._optimized_controller(), None
        policy = mode if mode in {"fcfs", "sjf"} else "fuzzy"
        log = schedule(self.processes, policy, ctl, table)
        self._show_result(log, title)
        if self.content.select() == str(self.analytics_page):
            self.show_analytics()

    def _show_result(self, log, title):
        stat = metrics(log)
        self._last_log = log
        self._last_title = title
        for item in self.tree.get_children(): self.tree.delete(item)
        for row in log:
            self.tree.insert("", "end", values=(row["pid"], row["arrival"], row["burst"], row["start"], row["finish"], row["waiting"], row["turnaround"]))
        for key, metric in (("waiting", "avg_waiting"), ("turnaround", "avg_turnaround"), ("max_wait", "max_waiting")):
            self.kpi_labels[key].configure(text=f"{stat[metric]:.1f}")
        self._analytics_cache_key = None
        self.status.set(f"{title}  •  {self.t('order')}: " + " → ".join(row["pid"] for row in log))
        return stat

    @staticmethod
    def _draw(host, figure, card=False):
        for child in host.winfo_children(): child.destroy()
        figure.patch.set_facecolor("white" if card else "#ffffff")
        canvas = FigureCanvasTkAgg(figure, master=host); canvas.draw(); canvas.get_tk_widget().pack(fill="both", expand=True)

    def _refresh_dashboard(self, redraw_membership=True):
        ctl = self._optimized_controller()
        log = schedule(self.processes, "fuzzy", ctl)
        self._show_result(log, self.t("optimized_result") if self.results else self.t("manual_result"))
        cache_key = (tuple(ctl.genes.tolist()), self.lang)
        if redraw_membership and cache_key != self._membership_cache_key:
            self._draw(self.membership_host, membership_figure(ctl.genes, self.lang), card=True)
            self._membership_cache_key = cache_key
        if self.ann:
            self.analytics_text.configure(text=TEXT[self.lang]["ann_metrics"].format(rmse=self.ann.metrics["test_rmse"], r2=self.ann.metrics["test_r2"], error=self.ann.metrics["max_abs_error"]))
        self._analytics_cache_key = None

    def start_optimization(self):
        try:
            runs, evaluations = int(self.runs_var.get()), int(self.evals_var.get())
            if runs < 1 or evaluations < 30: raise ValueError
        except (ValueError, tk.TclError):
            messagebox.showerror(self.t("invalid"), self.t("invalid_detail")); return
        cfg = OptimizationConfig(runs=runs, evaluations=evaluations, seed=2026)
        self._background(self.t("optimizing"), lambda: optimize_all(cfg, self._optimization_progress), self._optimization_done)

    def _optimization_progress(self, name, run, total, score, seconds):
        msg = self.t("optimization_progress").format(name=name, run=run, total=total, score=score, seconds=seconds)
        self.after(0, lambda msg=msg: self.status.set(msg))

    def _optimization_done(self, value):
        self.results = value; save_results(value, OPT_PATH)
        self._cached_controller = None; self._cached_genes = None; self._cached_priority_table = None
        best = min(value["best"], key=lambda name: value["best"][name]["train_fitness"])
        item = value["best"][best]
        self.policy_mode = "optimized"
        optimized_label = next((label for label, mode in self.policy_map.items() if mode == "optimized"), self.t("optimized"))
        self.policy_var.set(optimized_label)
        self._optimized_controller()
        self._refresh_dashboard(); self._analytics_cache_key = None; self.show_analytics()
        self.run_schedule("optimized")
        self.status.set(self.t("optimization_complete").format(name=best, fitness=item["train_fitness"],
            manual=value["manual"]["test"]["avg_waiting"], optimized=item["test"]["avg_waiting"]))

    def start_training(self):
        ctl = self._optimized_controller()
        self._background(self.t("training"), lambda: train_ann(ctl, ANNConfig()), self._training_done)

    def _training_done(self, ann):
        self.ann = ann; save_ann(ann, ANN_PATH)
        self.analytics_text.configure(text=TEXT[self.lang]["ann_metrics"].format(rmse=ann.metrics["test_rmse"], r2=ann.metrics["test_r2"], error=ann.metrics["max_abs_error"]))
        self._refresh_dashboard(); self._analytics_cache_key = None; self.show_analytics()
        self.status.set(self.t("train_done"))

    def _background(self, message, work, done):
        self.status.set(message)
        def worker():
            try:
                result = work()
                self.after(0, lambda result=result: done(result))
            except Exception as exc:
                details = str(exc)
                def report_error(details=details):
                    self.status.set(self.t("error")); messagebox.showerror(self.t("error"), details)
                self.after(0, report_error)
        threading.Thread(target=worker, daemon=True).start()

    def show_dashboard(self): self.content.select(self.dashboard_page)
    def show_analytics(self):
        self.content.select(self.analytics_page)
        ctl = self._optimized_controller()
        key = (tuple(ctl.genes.tolist()), self.lang, id(self.ann), tuple((r["pid"], r["start"], r["burst"]) for r in self._last_log))
        if key != self._analytics_cache_key:
            if self.ann:
                self.analytics_text.configure(text=TEXT[self.lang]["ann_metrics"].format(rmse=self.ann.metrics["test_rmse"], r2=self.ann.metrics["test_r2"], error=self.ann.metrics["max_abs_error"]))
            self._draw(self.gantt_host, gantt_figure({self._last_title: self._last_log}, self.lang), card=True)
            self._draw(self.analytics_plot, surface_figure(ctl, self.ann, self.lang), card=True)
            self._analytics_cache_key = key
    def show_about(self): self.content.select(self.about_page)


if __name__ == "__main__":
    SchedulerApp().mainloop()

