# -*- coding: utf-8 -*-
"""十二生肖识别 · 本地启动器。

双击桌面快捷方式（或运行本脚本）后：
1. 检查 127.0.0.1:7860 是否已有本项目的识别服务；
2. 没有则在本机启动 ``python -m src.app --port 7860``；
3. 服务就绪后自动打开浏览器；
4. 关闭启动器窗口时停止本次启动的服务。

本启动器只绑定 127.0.0.1，不向公网暴露任何端口，也不调用云端模型。
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 7860
URL = f"http://127.0.0.1:{PORT}"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if not PYTHON.exists():
    PYTHON = Path(sys.executable)

def _state_dir() -> Path:
    """日志放在仓库旁边的可写目录；若不可写则退回用户临时目录。"""
    candidates = [
        ROOT.parent / ".demo_state",
        Path(os.environ.get("TEMP", str(Path.home()))) / "ZodiacRecognition",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return candidate
        except Exception:
            continue
    # 最后的兜底：即便目录不可写，也不应阻止启动器导入；日志写入失败会被忽略。
    return Path(os.environ.get("TEMP", str(Path.home()))) / "ZodiacRecognition"


LOCAL_STATE = _state_dir()
SERVER_LOG = LOCAL_STATE / "demo_server.log"
LAUNCHER_LOG = LOCAL_STATE / "launcher.log"

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def log_launcher(message: str) -> None:
    try:
        with LAUNCHER_LOG.open("a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
    except Exception:
        pass


def service_ok() -> bool:
    """True when the local Gradio page is up and looks like our app."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(URL, timeout=1.8) as r:
            if r.status != 200:
                return False
            text = r.read(200_000).decode("utf-8", "ignore")
            return ("十二生肖识别" in text) or ("gradio" in text.lower())
    except Exception:
        return False


def port_in_use() -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex(("127.0.0.1", PORT)) == 0
    except Exception:
        return False


def listener_pid() -> int | None:
    """返回监听 7860 的 Windows 进程 PID（只用于停止本机服务）。"""
    cmd = (
        f"Get-NetTCPConnection -State Listen -LocalPort {PORT} "
        "-ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty OwningProcess"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", cmd],
            text=True, stderr=subprocess.DEVNULL, timeout=8,
            creationflags=CREATE_NO_WINDOW,
        )
        value = out.strip().splitlines()[0].strip() if out.strip() else ""
        return int(value) if value.isdigit() else None
    except Exception:
        return None


def terminate_process(proc: subprocess.Popen | None, timeout: float = 6.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=3.0)
        except Exception:
            pass
    except Exception:
        pass


def stop_service(proc: subprocess.Popen | None = None) -> bool:
    """停止本项目在本机 7860 端口上的识别服务。"""
    try:
        if proc is not None:
            terminate_process(proc)
        # 如果服务是先前的启动器/终端启动的，按监听端口找到 PID 再停止。
        if port_in_use() or service_ok():
            pid = listener_pid()
            if pid:
                log_launcher(f"taskkill PID={pid}")
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=CREATE_NO_WINDOW,
                )
        deadline = time.time() + 8.0
        while time.time() < deadline and (port_in_use() or service_ok()):
            time.sleep(0.25)
        return not port_in_use() and not service_ok()
    except Exception:
        log_launcher("stop_service failed:\n" + traceback.format_exc())
        return False


def browser_candidates() -> list[Path]:
    """优先使用已安装的 Chrome / Edge，而不是依赖可能失效的系统默认关联。"""
    roots = []
    for key in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        value = os.environ.get(key)
        if value:
            roots.append(Path(value))
    # 少量常见的绝对兜底路径，处理环境变量缺失或被改写的情况。
    roots.extend([
        Path(r"C:\Program Files"),
        Path(r"C:\Program Files (x86)"),
    ])
    out: list[Path] = []
    for root in roots:
        out.append(root / "Google" / "Chrome" / "Application" / "chrome.exe")
    for root in roots:
        out.append(root / "Microsoft" / "Edge" / "Application" / "msedge.exe")
    # 去重并保持优先级
    seen = set()
    unique = []
    for p in out:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def open_app_browser() -> bool:
    """用本机真实可用的浏览器打开本项目的本地页面。

    本机从 pythonw 直接启动浏览器时，用户 AppData 下的浏览器数据目录
    出现权限拒绝（Crashpad/settings.dat 0x5），默认关联的 SLBrowser 也不
    显示窗口。因此优先用 Chrome 的 --app 模式打开一个独立窗口：使用可写的
    专用 profile（仓库上级 .demo_state/browser_profile_chrome），并关闭
    该受限进程的 Chromium sandbox（仅打开 127.0.0.1，且不读取用户日常
    浏览器数据）。没有 Chrome/Edge 时才回退到 Shell.Application 或
    webbrowser。
    """
    for exe in browser_candidates():
        if not exe.exists() or exe.name.lower() not in ("chrome.exe", "msedge.exe"):
            continue
        profile = LOCAL_STATE / ("browser_profile_" + exe.stem.lower())
        try:
            profile.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(exe),
                f"--user-data-dir={profile}",
                "--no-first-run",
                "--no-default-browser-check",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-crash-reporter",
                "--disable-breakpad",
                f"--app={URL}",
            ]
            subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW,
            )
            log_launcher(f"open browser app window: {exe.name} profile={profile}")
            return True
        except Exception:
            log_launcher(f"open browser app window failed {exe}:\n" + traceback.format_exc())

    try:
        # 后备1：通过 Shell.Application（ShellExecute）交给系统默认浏览器。
        ps_cmd = (
            "$shell = New-Object -ComObject Shell.Application; "
            f"$shell.ShellExecute('{URL}', '', '', 'open', 1)"
        )
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
        )
        log_launcher("open browser via Shell.Application.ShellExecute (default browser)")
        return True
    except Exception:
        log_launcher("explorer.exe browser open failed:\n" + traceback.format_exc())
    # 后备2：Python webbrowser 默认分支。
    try:
        ok = webbrowser.open_new_tab(URL)
        log_launcher(f"webbrowser fallback -> {ok}")
        return bool(ok)
    except Exception:
        log_launcher("webbrowser fallback failed:\n" + traceback.format_exc())
        return False


class Launcher:
    """Tkinter 小窗口。状态：checking → starting → running → stopping → stopped/error。"""

    def __init__(self):
        import tkinter as tk
        from tkinter import messagebox

        self.tk = tk
        self.messagebox = messagebox
        self.win = tk.Tk()
        self.win.title("十二生肖识别 · 本地启动器")
        self.win.configure(bg="#F4F7FA")
        self.win.resizable(False, False)
        self.win.protocol("WM_DELETE_WINDOW", self.on_close)
        try:
            icon = ROOT / "assets" / "zodiac_launcher.ico"
            if icon.exists():
                self.win.iconbitmap(default=str(icon))
        except Exception:
            pass

        self.proc: subprocess.Popen | None = None
        self.log_handle = None
        self.state = "checking"
        self._closing = False
        self._opening_browser = False
        self._build_ui()
        self.win.after(180, self._bootstrap)

    # ---- UI -----------------------------------------------------------
    def _build_ui(self) -> None:
        tk = self.tk
        W, H = 570, 385
        sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
        self.win.geometry(f"{W}x{H}+{(sw - W) // 2}+{(sh - H) // 2}")

        header = tk.Frame(self.win, bg="#1F3B57", height=105)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header, text="十二生肖识别", bg="#1F3B57", fg="white",
            font=("Microsoft YaHei UI", 23, "bold"),
        ).pack(anchor="w", padx=28, pady=(20, 0))
        tk.Label(
            header, text="本地识别 · ResNet50 · 离线可用 · 不需要公网",
            bg="#1F3B57", fg="#D7E3EF", font=("Microsoft YaHei UI", 10),
        ).pack(anchor="w", padx=30, pady=(3, 0))

        body = tk.Frame(self.win, bg="#F4F7FA")
        body.pack(fill="both", expand=True, padx=28, pady=17)
        status_row = tk.Frame(body, bg="#F4F7FA")
        status_row.pack(fill="x")
        self.dot = tk.Canvas(status_row, width=22, height=22, bg="#F4F7FA",
                             highlightthickness=0)
        self.dot.pack(side="left", padx=(0, 8))
        self.dot_id = self.dot.create_oval(5, 5, 17, 17, fill="#93A3B3", outline="")
        self.status_var = tk.StringVar(value="正在检查本机服务…")
        tk.Label(
            status_row, textvariable=self.status_var, bg="#F4F7FA", fg="#172B3E",
            font=("Microsoft YaHei UI", 15, "bold"),
        ).pack(side="left")

        self.detail_var = tk.StringVar(value=" ")
        tk.Label(
            body, textvariable=self.detail_var, bg="#F4F7FA", fg="#5C6F80",
            font=("Microsoft YaHei UI", 10), justify="left", wraplength=510,
        ).pack(anchor="w", padx=30, pady=(5, 5))
        tk.Label(
            body, text=f"本机地址  {URL}", bg="#F4F7FA", fg="#1F3B57",
            font=("Consolas", 10), anchor="w",
        ).pack(anchor="w", padx=30, pady=(0, 13))

        buttons = tk.Frame(body, bg="#F4F7FA")
        buttons.pack(fill="x", padx=2, pady=(0, 10))
        self.btn_primary = tk.Button(
            buttons, text="正在检查…", command=self.primary_action,
            font=("Microsoft YaHei UI", 12, "bold"), fg="white", bg="#1F3B57",
            activeforeground="white", activebackground="#2E5A7A",
            relief="flat", bd=0, cursor="hand2", padx=16, pady=10,
        )
        self.btn_primary.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_stop = tk.Button(
            buttons, text="停止服务", command=self.stop_async,
            font=("Microsoft YaHei UI", 11), fg="#1F3B57", bg="#E1E8F0",
            activeforeground="#1F3B57", activebackground="#CDD9E5",
            relief="flat", bd=0, cursor="hand2", padx=16, pady=10,
        )
        self.btn_stop.pack(side="left", padx=(0, 8))
        self.btn_exit = tk.Button(
            buttons, text="退出", command=self.on_close,
            font=("Microsoft YaHei UI", 11), fg="#405466", bg="#F4F7FA",
            activeforeground="#1F3B57", activebackground="#E4EAF1",
            relief="flat", bd=0, cursor="hand2", padx=13, pady=10,
        )
        self.btn_exit.pack(side="left")

        tk.Label(
            body, text="关闭此窗口会停止本地识别服务；图片只在本机处理，不会上传到云端。",
            bg="#F4F7FA", fg="#7A8B9B", font=("Microsoft YaHei UI", 9),
        ).pack(anchor="w", padx=2)

    def _paint_dot(self, color: str) -> None:
        self.dot.itemconfig(self.dot_id, fill=color)

    def _set_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        try:
            self.btn_primary.config(state=state)
            self.btn_exit.config(state=state)
        except Exception:
            pass

    # ---- state transitions -------------------------------------------
    def _bootstrap(self) -> None:
        threading.Thread(target=self._bootstrap_worker, daemon=True).start()

    def _bootstrap_worker(self) -> None:
        if service_ok():
            if self._closing:
                return
            self.win.after(0, lambda: self._enter_running("检测到已有本机识别服务。", open_browser=True))
        elif port_in_use():
            if self._closing:
                return
            self.win.after(0, lambda: self._enter_error("端口 7860 已被其他程序占用，请关闭该程序后重试。"))
        else:
            if self._closing:
                return
            self.win.after(0, self.start_async)

    def _enter_starting(self) -> None:
        self.state = "starting"
        self._paint_dot("#D98E04")
        self.status_var.set("正在启动识别服务…")
        self.detail_var.set("正在加载本地 ResNet50 权重，请稍候；成功后会自动打开识别页面。")
        self.btn_primary.config(text="正在启动…", state="disabled")
        self.btn_stop.config(state="disabled")
        self.btn_exit.config(state="normal")

    def start_async(self) -> None:
        if self.state in ("starting", "stopping", "running"):
            return
        if self.proc is not None and self.proc.poll() is not None:
            self.proc = None
        if port_in_use() and not service_ok():
            self._enter_error("端口 7860 已被其他程序占用，请关闭该程序后重试。")
            return
        self._enter_starting()
        threading.Thread(target=self._start_worker, daemon=True).start()

    def _start_worker(self) -> None:
        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            self.log_handle = SERVER_LOG.open("ab")
            self.log_handle.write(
                ("\n" + "=" * 70 + f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] launching demo\n").encode("utf-8")
            )
            self.log_handle.flush()
            cmd = [str(PYTHON), "-u", "-m", "src.app", "--port", str(PORT)]
            self.proc = subprocess.Popen(
                cmd, cwd=str(ROOT), env=env,
                stdout=self.log_handle, stderr=subprocess.STDOUT,
                creationflags=CREATE_NO_WINDOW,
            )
            deadline = time.time() + 120
            ready = False
            while time.time() < deadline:
                if self._closing:
                    terminate_process(self.proc)
                    self.win.after(0, lambda: self._enter_stopped("启动已取消。"))
                    return
                if self.proc.poll() is not None:
                    break
                if service_ok():
                    ready = True
                    break
                time.sleep(0.5)
            if not ready:
                terminate_process(self.proc)
                self.win.after(0, lambda: self._enter_error(
                    "服务没有在预期时间内启动。请查看日志：" + str(SERVER_LOG)
                ))
                return
            self.win.after(0, lambda: self._enter_running("模型已加载，服务运行中。", open_browser=True))
        except Exception:
            log_launcher("start_worker failed:\n" + traceback.format_exc())
            self.win.after(0, lambda: self._enter_error("启动失败，请查看日志：" + str(SERVER_LOG)))

    def _enter_running(self, detail: str, open_browser: bool = False) -> None:
        if self._closing:
            self.stop_async()
            return
        self.state = "running"
        self._paint_dot("#2E7D32")
        self.status_var.set("服务运行中")
        self.detail_var.set(detail)
        self.btn_primary.config(text="打开识别页面", state="normal")
        self.btn_stop.config(state="normal")
        self.btn_exit.config(state="normal")
        if open_browser and not self._opening_browser:
            self._opening_browser = True
            if not open_app_browser():
                self.detail_var.set("浏览器自动打开失败，请手动访问：" + URL)
            self.win.after(1200, lambda: setattr(self, "_opening_browser", False))

    def _enter_stopped(self, message: str = "服务已停止。") -> None:
        self.state = "stopped"
        self._paint_dot("#93A3B3")
        self.status_var.set("服务未启动")
        self.detail_var.set(message)
        self.btn_primary.config(text="启动并打开页面", state="normal")
        self.btn_stop.config(state="disabled")
        self.btn_exit.config(state="normal")
        if self.log_handle is not None:
            try:
                self.log_handle.close()
            except Exception:
                pass
            self.log_handle = None
        if self._closing:
            self.win.after(50, self._destroy)

    def _enter_error(self, message: str) -> None:
        self.state = "error"
        self._paint_dot("#C62828")
        self.status_var.set("服务未启动")
        self.detail_var.set(message)
        self.btn_primary.config(text="重试启动", state="normal")
        self.btn_stop.config(state="disabled")
        self.btn_exit.config(state="normal")

    # ---- actions ------------------------------------------------------
    def primary_action(self) -> None:
        if self.state == "running":
            if not open_app_browser():
                self.detail_var.set("浏览器自动打开失败，请手动访问：" + URL)
        elif self.state in ("stopped", "error"):
            self.start_async()

    def stop_async(self) -> None:
        if self.state not in ("running", "starting"):
            return
        self.state = "stopping"
        self._paint_dot("#D98E04")
        self.status_var.set("正在停止服务…")
        self.detail_var.set("正在关闭本机识别进程。")
        self.btn_primary.config(state="disabled")
        self.btn_stop.config(state="disabled")
        self.btn_exit.config(state="disabled")
        threading.Thread(target=self._stop_worker, daemon=True).start()

    def _stop_worker(self) -> None:
        ok = stop_service(self.proc)
        self.proc = None
        if ok:
            self.win.after(0, lambda: self._enter_stopped("服务已停止，端口 7860 已释放。"))
        else:
            self.win.after(0, lambda: self._enter_error("服务未能完全停止，请重试或关闭终端中的相关进程。"))

    def _watch_process(self) -> None:
        if self.state == "running" and self.proc is not None and self.proc.poll() is not None:
            self.proc = None
            self._enter_stopped("识别服务已退出。")
        if not self._closing:
            self.win.after(1500, self._watch_process)

    def _destroy(self) -> None:
        try:
            self.win.destroy()
        except Exception:
            pass

    def on_close(self) -> None:
        if self.state in ("stopped", "error", "checking"):
            self._closing = True
            self._destroy()
            return
        if self.state == "stopping":
            self._closing = True
            return
        self._closing = True
        if self.state == "starting":
            self.status_var.set("正在取消启动…")
            # start worker 发现该标记后会终止服务、进入 stopped 并销毁窗口。
            return
        if self.state == "running":
            self.status_var.set("正在停止服务…")
            self.btn_primary.config(state="disabled")
            self.btn_stop.config(state="disabled")
            self.btn_exit.config(state="disabled")
            threading.Thread(target=self._stop_worker, daemon=True).start()

    def run(self) -> None:
        self.win.after(1500, self._watch_process)
        self.win.mainloop()


def cli_status() -> int:
    print("running" if service_ok() else "stopped")
    return 0 if service_ok() else 1


def cli_stop() -> int:
    ok = stop_service()
    print("stopped" if ok else "failed")
    return 0 if ok else 1


def main() -> int:
    # 打开 GUI 时提高高 DPI 屏幕上的清晰度。
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    if "--status" in sys.argv:
        return cli_status()
    if "--stop" in sys.argv:
        return cli_stop()
    try:
        app = Launcher()
        app.run()
        return 0
    except Exception:
        log_launcher("fatal:\n" + traceback.format_exc())
        try:
            from tkinter import messagebox
            messagebox.showerror("十二生肖识别启动器", "启动器发生错误，请查看日志：\n" + str(LAUNCHER_LOG))
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
