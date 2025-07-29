## 📅 Project Overview & Goals (Updated Daily)

### 📌 General Objective
Design and implement a lightweight IDS (Intrusion Detection System) for VANETs (Vehicular Ad-hoc Networks) that detects attacks **not covered in existing literature**, using:
- Synthetic VANET data
- Machine learning
- Trust score framework

---

### ✅ Day 1 Goals (Simulation Planning & Structure)

#### 🎯 Objectives
- Finalize project directory structure
- Define data format for synthetic VANET messages
- Choose the types of attacks to simulate
- Outline plan for synthetic data generation

#### 💡 Data Format
Each simulated vehicle message will include:
- `timestamp`
- `vehicle_id`
- `x`, `y` (position)
- `speed`
- `heading`
- `attack_label` (0 = normal, 1 = attack)

#### 🚨 Planned Attacks to Detect

| Attack Type     | Description |
|-----------------|-------------|
| **GPS Spoofing** | Fake position injected into a vehicle’s message (jump in x/y) |
| **Replay Attack** | Re-sending old valid data to confuse the system |
| **Wormhole (optional)** | Sudden unrealistic relocation far from the current position |

We will simulate both **normal vehicle behavior** and these **malicious behaviors**, then label the data for supervised ML training.

---

### 🧠 Upcoming Plan Summary

| Phase | Task |
|-------|------|
| **Data Generation** | Create synthetic VANET logs with labeled attacks |
| **Preprocessing** | Extract features (e.g., speed change, location delta, heading shift) |
| **Training** | Train ML model (e.g., Random Forest or LightGBM) to classify normal vs attack |
| **Trust Score** | Add a scoring system per vehicle to quantify suspicious behavior over time |
| **Evaluation** | Test IDS accuracy + visualize trust score evolution |

---

### Notes

> This plan may evolve as the project progresses. The goal is to keep the IDS realistic, fast, and aligned with VANET research expectations while exploring new angles.

