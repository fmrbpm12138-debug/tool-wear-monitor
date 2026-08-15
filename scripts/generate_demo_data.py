from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "demo_multisensor.csv"

rng = np.random.default_rng(42)
fs = 2000
seconds = 8
t = np.arange(0, seconds, 1/fs)

# Synthetic signals for interface testing only; not physical experimental data.
wear_factor = np.linspace(0.0, 1.0, len(t))
force = (120 + 12*np.sin(2*np.pi*18*t) + 4*rng.normal(size=len(t)) + 15*wear_factor)
vibration = (0.4*np.sin(2*np.pi*120*t) + 0.18*np.sin(2*np.pi*260*t) + 0.12*rng.normal(size=len(t)) + 0.12*wear_factor)
ae = (0.15*np.sin(2*np.pi*420*t) + 0.10*rng.normal(size=len(t)))
# Add sparse burst-like events whose occurrence grows slightly over time.
mask = rng.random(len(t)) < (0.001 + 0.002*wear_factor)
ae[mask] += rng.normal(0.8, 0.2, size=mask.sum())

# X/Y 分量（模拟真实测力仪/加速度计双轴输出；仅用于验证 4 通道真模型推理链路）
force_x = force * 0.85 + 2.0*rng.normal(size=len(t))
force_y = force * 0.65 + 1.5*np.sin(2*np.pi*11*t) + 3.0*rng.normal(size=len(t))
vib_x = vibration * 0.9 + 0.03*rng.normal(size=len(t))
vib_y = vibration * 0.7 + 0.05*np.sin(2*np.pi*310*t) + 0.04*rng.normal(size=len(t))

vb = 0.05 + 0.18*wear_factor
stage = np.where(vb < 0.10, "initial", np.where(vb < 0.20, "normal", "rapid"))

df = pd.DataFrame({
    "timestamp": t,
    "force": force,
    "force_x": force_x,
    "force_y": force_y,
    "vibration": vibration,
    "vib_x": vib_x,
    "vib_y": vib_y,
    "ae": ae,
    "vb": vb,
    "wear_stage": stage,
})
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)
print(OUT)
