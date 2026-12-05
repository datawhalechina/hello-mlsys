"""第 2 章共享：AMD GPU 能耗采样与积分（Ch0 §0.3 功耗口径：W、板卡级、记录采样间隔）。

AMD 侧没有 NVML total-energy 那样的累计能量计数器，且 SMU 在卡空闲时休眠
（rocm-smi 报 `energy_count_*: Unexpected data received` / concise 全 N/A，
sysfs `power1_average` 返回 EBUSY）。本模块用"keep-alive 唤醒 + sysfs 功率采样 +
梯形积分 + 空闲基线扣除"补上这一层：

  KeepAlive    后台线程每 period 发一个小 matmul，保持 SMU 唤醒。空闲功耗 ~15 W
               （完全休眠 ~5 W）；空闲窗与负载窗用同一 keep-alive，扣除时误差相消。
  PowerSource  读 sysfs hwmon `power1_average`（进程内，µs 级，适合 0.5 s 采样）。
               单位坑：本机 amdgpu driver 该属性是 **µW**（317,000,000 → 317 W，
               与 rocm-smi 读数一致），不是 hwmon 惯例的 mW —— 按量级自动归一。
               `rocm-smi --showpower` 仅作对账，不进采样回路（子进程启动 ~0.5 s）。
  EnergyMeter  采样线程 + `mark()` 取单调时钟时间戳，窗口能量 = 梯形积分。
  gpu_topology()  torch 索引 → BDF → hwmon 路径的自动映射（BDF 排序 = 设备枚举序）。

口径（与 NVIDIA sandbox meter 对齐，便于日后接入）：
  gross = ∫_窗口 P dt（含空闲底噪）
  net   = gross − idle_w × 窗口长（idle_w = 空闲窗样本中位数）
  per_request = net / 请求数
  缺失的样本记失败计数，不填 0——"没有读数"与"读数为 0"是两回事。
"""
import glob
import math
import os
import re
import statistics
import subprocess
import threading
import time

import torch

SAMPLE_PERIOD_S = 0.5   # 采样周期（Ch0 协议要求记录采样间隔）
KEEP_ALIVE_PERIOD_S = 0.5  # keep-alive 间隔，与采样同频避免相位漂移
KEEP_ALIVE_SIZE = 256   # 小 matmul 边长（µs 级 GPU 时间，平均功耗贡献 < 1 W）


# ---- 拓扑发现 ------------------------------------------------------------------------------------------------------

def gpu_topology() -> dict:
    """torch 设备索引 → {name, bdf, hwmon, rocm_smi_idx} 的映射。

    映射链：/sys/class/drm/card*/device 按 BDF 排序 = PCI 枚举序 = torch 与
    rocm-smi 的设备序；hwmon 索引通过 hwmon*/device 符号链接回指 BDF 匹配。
    `HIP_VISIBLE_DEVICES` 只隐藏卡、不影响 sysfs，所以 torch 设备 i 对应的是
    **可见卡列表**里的第 i 张，而不是 sysfs 全量列表的第 i 张 —— 这里按可见性
    对齐后再挂 torch 名字（进程内权威）。
    返回 {"gpus": [{...}], "n_torch", "n_sysfs"}；调用方选定卡后须确认其
    hwmon 非 None，并把整个拓扑原样落盘进结果 JSON，任何错配在工件里可见。
    """
    hwmon_by_bdf = {}
    for m in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            if open(os.path.join(m, "name")).read().strip() != "amdgpu":
                continue
        except Exception:
            continue
        try:
            bdf = os.path.basename(os.path.realpath(os.path.join(m, "device")))
            hwmon_by_bdf[bdf] = m
        except Exception:
            continue
    cards = []
    for c in sorted(glob.glob("/sys/class/drm/card*")):
        # 只要 card<N>（纯数字）；card*-DP-* 等显示输出节点也有 device 目录
        if not re.fullmatch(r"card\d+", os.path.basename(c)) \
           or not os.path.isdir(os.path.join(c, "device")):
            continue
        try:
            bdf = os.path.basename(os.path.realpath(os.path.join(c, "device")))
        except Exception:
            continue
        cards.append((bdf, os.path.join(c, "device")))
    cards.sort(key=lambda x: x[0])
    vis = os.environ.get("HIP_VISIBLE_DEVICES", "all").strip()
    visible = cards
    if vis not in ("all", ""):
        visible = [cards[int(i)] for i in vis.split(",") if i.strip() != ""]
    n_torch = torch.cuda.device_count()
    gpus = []
    for i, (bdf, dev) in enumerate(visible):
        gpus.append({
            "torch_idx": i,
            "name": torch.cuda.get_device_name(i) if i < n_torch else "unknown",
            "bdf": bdf,
            "pci_id": _pci_id(dev),
            "hwmon": hwmon_by_bdf.get(bdf),
            "rocm_smi_idx": cards.index((bdf, dev)),
        })
    return {"gpus": gpus, "n_torch": n_torch, "n_sysfs": len(cards)}


def _pci_id(dev_dir: str) -> str:
    try:
        for line in open(os.path.join(dev_dir, "uevent")):
            if line.startswith("PCI_ID="):
                return line.split("=", 1)[1].strip()
    except Exception:
        pass
    return "unknown"


# ---- 功率源 --------------------------------------------------------------------------------------------------------

def normalize_w(raw: float) -> float:
    """sysfs `power1_average` 原始值 → W。

    本机 amdgpu driver 报 µW（317,000,000 → 317 W，与 rocm-smi 对账一致）；
    部分内核版本按 hwmon 惯例报 mW。量级判据：可信板卡功耗 < 1000 W，
    故 raw > 1e6 判为 µW，否则判为 mW。
    """
    if raw <= 0 or not math.isfinite(raw):
        return float("nan")
    return raw / 1e6 if raw > 1e6 else raw / 1e3


def rocm_smi_power_w(rocm_smi_idx: int) -> float:
    """`rocm-smi --showpower` 一次性读数（W），仅用于对账，不进采样回路。失败返回 nan。"""
    try:
        out = subprocess.run(["rocm-smi", "--showpower"], capture_output=True, text=True, timeout=20).stdout
        m = re.search(rf"GPU\[{rocm_smi_idx}\][^\n]*Power \(W\):\s*([\d.]+)", out)
        return float(m.group(1)) if m else float("nan")
    except Exception:
        return float("nan")


class PowerSource:
    """一张卡的功率读数：sysfs 主路（µW 归一），rocm-smi 备路（对账）。"""

    def __init__(self, gpu: dict):
        self.gpu = gpu
        self.path = os.path.join(gpu["hwmon"], "power1_average") if gpu.get("hwmon") else None
        self.source = "sysfs" if self.path else "rocm_smi"

    def read_w(self):
        """当前板卡功耗 W；读不到返回 None（不填 0）。"""
        try:
            if self.path:
                return normalize_w(float(open(self.path).read().strip()))
            return rocm_smi_power_w(self.gpu["rocm_smi_idx"])
        except Exception:
            return None


# ---- keep-alive 与能量表 ------------------------------------------------------

class KeepAlive(threading.Thread):
    """小 matmul 保活：SMU 休眠时功率读数会失效（EBUSY / N/A），
    每 period 一发 µs 级 matmul 让卡保持"清醒空闲"。空闲与负载窗同享此开销，
    基线扣除时相消。"""

    def __init__(self, device: str = "cuda:1", period_s=KEEP_ALIVE_PERIOD_S, size=KEEP_ALIVE_SIZE):
        super().__init__(daemon=True)
        self.device, self.period_s, self.size = device, period_s, size
        self.stop_evt = threading.Event()

    def run(self):
        a = torch.randn(self.size, self.size, device=self.device)
        while not self.stop_evt.is_set():
            a @ a
            torch.cuda.synchronize()
            self.stop_evt.wait(self.period_s)

    def stop(self):
        self.stop_evt.set()


class EnergyMeter(threading.Thread):
    """窗口能量积分器：后台每 period_s 采一次功率，`mark()` 打单调时钟戳。

    energy_j(start, end)：梯形积分；样本不覆盖窗口返回 None（缺数据不出数）。
    idle_w(start, end)：窗口内样本中位数，作为空闲底噪。
    """

    def __init__(self, source: PowerSource, period_s=SAMPLE_PERIOD_S):
        super().__init__(daemon=True)
        self.source, self.period_s = source, period_s
        self.samples = []          # (monotonic_s, W)
        self.missed = 0            # 读数失败次数（不落 0，只计数）
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_w = None

    def run(self):
        while not self._stop.is_set():
            w = self.source.read_w()
            with self._lock:
                if w is None or not math.isfinite(w):
                    self.missed += 1
                else:
                    self.samples.append((time.monotonic(), w))
                    self._latest_w = w
            self._stop.wait(self.period_s)

    @property
    def latest_w(self):
        with self._lock:
            return self._latest_w

    def mark(self):
        """当前单调时钟戳（s），供窗口定界。"""
        return time.monotonic()

    def _window(self, start, end):
        with self._lock:
            pts = [p for p in self.samples if start <= p[0] <= end]
        return pts

    def energy_j(self, start, end):
        """[start, end] 的 ∫P dt（J）。窗口端点由最近样本线性延拓。"""
        pts = self._window(start, end)
        if len(pts) < 2 or end <= start:
            return None
        knots = [(start, pts[0][1])] + pts + [(end, pts[-1][1])]
        return sum((t2 - t1) * (w1 + w2) / 2 for (t1, w1), (t2, w2) in zip(knots, knots[1:]))

    def idle_w(self, start, end):
        """窗口内样本中位数（W）。"""
        pts = self._window(start, end)
        return statistics.median(w for _, w in pts) if len(pts) >= 3 else None

    def stop(self):
        self._stop.set()


# ---- 组装 --------------------------------------------------------------------

def start_meter(gpu: dict, device: str, period_s=SAMPLE_PERIOD_S):
    """一键起 keep-alive + 采样，返回 (keep_alive, meter)。调用方负责 stop 两者。"""
    keep = KeepAlive(device=device)
    meter = EnergyMeter(PowerSource(gpu), period_s=period_s)
    keep.start()
    meter.start()
    return keep, meter
