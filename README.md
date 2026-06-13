# Fuzzy Logic & Computer Vision for Safety Monitoring

A real-time occupational health & safety (OHS) monitoring system that fuses **environmental sensor data** and **computer vision** through a **Mamdani fuzzy inference engine** to produce a single, human-readable risk score (Safe / Warning / Critical).

The system watches a worksite through a camera and a set of ESP32 sensors, detects helmet (PPE) violations with YOLOv8, measures how long a worker stays unprotected, and combines that with gas concentration and heat index to decide *how dangerous the situation actually is* — not just whether a single threshold was crossed.

---

## Why fuzzy logic?

Real safety risk is not binary. A small gas leak is fine; the same leak in high heat while a worker has been helmetless for two minutes is not. Hard `if` thresholds can't express this kind of overlapping, gradual danger.

This project uses a **Mamdani Fuzzy Inference System** with three inputs and one output:

| Input (antecedent) | Range | Source |
|---|---|---|
| Gas concentration | 0 – 2500 PPM | ESP32 gas sensor |
| Heat index | 20 – 50 °C | ESP32 temp + humidity (NOAA heat index) |
| PPE violation duration | 0 – 60 min | YOLOv8 helmet detection (computer vision) |

| Output (consequent) | Range | Levels |
|---|---|---|
| Risk score | 0 – 100 | Safe (≤40) · Warning (≤70) · Critical (>70) |

A full **27-rule base** covers the entire input space, and **Center of Area (CoA)** defuzzification turns the fuzzy result back into a crisp 0–100 score. The engine is designed to **fail safe** — if computation is ever impossible, it returns the maximum (Critical) score rather than a false "safe".

---

## How computer vision feeds the logic

The vision layer (`vision_module.py`) runs YOLOv8 on the live camera feed:

- Detects two classes: **head (no helmet → violation)** and **helmet (safe)**
- Uses class-specific confidence thresholds to reduce false alarms
- Tracks the **continuous duration** of a no-helmet state using a monotonic clock (immune to system clock changes)
- A short grace period prevents a single missed frame from resetting the timer

That violation duration is exactly the third input the fuzzy engine needs, so the camera output flows straight into the risk calculation with no translation.

---

## System architecture

```
   ESP32 sensors                Camera
 (gas, temp, hum)              (worksite)
        │                          │
        ▼                          ▼
 serial_reader.py          vision_module.py
 (UART, NOAA heat          (YOLOv8 PPE
  index, validation)        detection + timer)
        │                          │
        │   gas, heat_index        │  ppe_duration
        └────────────┬─────────────┘
                     ▼
              fuzzy_engine.py
        (Mamdani FIS · 27 rules · CoA)
                     │
                     ▼  risk score 0–100
              main_dashboard.py
            (PyQt6 GUI "Project Shield")
```

Everything heavy (serial I/O, YOLO inference, fuzzy computation) runs on background `QThread`s, so the PyQt6 GUI never freezes.

---

## Project structure

| File | Role |
|---|---|
| `main_dashboard.py` | PyQt6 GUI front-end; orchestrates all workers |
| `fuzzy_engine.py` | Mamdani fuzzy inference engine (scikit-fuzzy) |
| `vision_module.py` | YOLOv8 helmet / PPE violation detection + timing |
| `serial_reader.py` | ESP32 UART reader, parsing, heat-index calc, auto-reconnect |
| `esp32_firmware/` | Arduino firmware for the ESP32 sensor node |
| `best.pt` | Custom-trained YOLOv8 helmet-detection model |
| `yolov8n.pt` | Base YOLOv8 model |

---

## Installation

Requires **Python 3.10+**.

```bash
pip install ultralytics opencv-python PyQt6 numpy scikit-fuzzy pyserial colorama
```

> `colorama` is optional (nicer colored console logs); everything works without it.

---

## Usage

Run the full dashboard:

```bash
python main_dashboard.py
```

You can also test individual modules on their own:

```bash
python vision_module.py     # camera + helmet detection only
python serial_reader.py     # sensor stream (has a hardware-free simulation mode)
python fuzzy_engine.py      # fuzzy engine self-test
```

If no ESP32 is connected, the serial reader falls back to a built-in **simulation mode** that generates realistic sensor values, so the system can be demonstrated without hardware.

---

## Hardware

- **ESP32** development board
- **MQ2 gas sensor**
- **DHT11 temperature & humidity sensor**
- **USB camera** or webcam

The ESP32 streams frames over serial in the format:

```
GAS:950,TEMP:32.5,HUM:70.0
```

---

## Notes

- The fuzzy engine is **thread-safe** (the stateful simulation is lock-guarded).
- Heat index is computed using the **NOAA formula** from temperature and humidity.
- Invalid or missing sensor readings fall back to the last known good value (data holding) instead of crashing.
