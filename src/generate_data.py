import csv
import random
import math
import os

# --- Parameters ---
NUM_VEHICLES = 100
SIM_TIME = 60  # seconds
TIME_STEP = 0.1
OUTPUT_PATH = os.path.join("data", "vanet_dataset.csv")

# --- Attack Settings ---
GPS_ATTACKERS = 5
REPLAY_ATTACKERS = 5
WORMHOLE_ATTACKERS = 2
SPOOF_CHANCE = 0.005
REPLAY_CHANCE = 0.005
WORMHOLE_CHANCE = 0.002

# --- Vehicle Initialization ---
def init_vehicles(num_vehicles):
    vehicles = {}
    for i in range(num_vehicles):
        vid = f"V{i+1}"
        vehicles[vid] = {
            "x": random.uniform(0, 1000),
            "y": random.uniform(0, 1000),
            "speed": random.uniform(15, 30),     # m/s (54–108 km/h)
            "heading": random.uniform(0, 360)     # degrees
        }
    return vehicles

# --- Main Simulation ---
def simulate():
    vehicle_ids = [f"V{i+1}" for i in range(NUM_VEHICLES)]
    vehicle_states = init_vehicles(NUM_VEHICLES)

    # Assign attack roles
    gps_attackers = random.sample(vehicle_ids, GPS_ATTACKERS)
    replay_pool = list(set(vehicle_ids) - set(gps_attackers))
    replay_attackers = random.sample(replay_pool, REPLAY_ATTACKERS)
    wormhole_pool = list(set(replay_pool) - set(replay_attackers))
    wormhole_attackers = random.sample(wormhole_pool, WORMHOLE_ATTACKERS)

    # For replay memory
    replay_memory = {vid: [] for vid in replay_attackers}
    current_time = 0.0
    rows = []

    while current_time <= SIM_TIME:
        for vid in vehicle_ids:
            state = vehicle_states[vid]
            attack_label = 0

            # Save state for replay
            if vid in replay_attackers:
                replay_memory[vid].append({
                    "x": state["x"],
                    "y": state["y"],
                    "speed": state["speed"],
                    "heading": state["heading"]
                })

            # --- Inject Attacks ---
            if vid in gps_attackers and random.random() < SPOOF_CHANCE:
                state["x"] += random.uniform(200, 500)
                state["y"] += random.uniform(200, 500)
                attack_label = 1

            elif vid in replay_attackers and len(replay_memory[vid]) > 10 and random.random() < REPLAY_CHANCE:
                past = random.choice(replay_memory[vid])
                state["x"] = past["x"]
                state["y"] = past["y"]
                state["speed"] = past["speed"]
                state["heading"] = past["heading"]
                attack_label = 1

            elif vid in wormhole_attackers and random.random() < WORMHOLE_CHANCE:
                state["x"] = random.uniform(2000, 5000)
                state["y"] = random.uniform(2000, 5000)
                attack_label = 1

            # --- Movement ---
            heading_rad = math.radians(state["heading"])
            dx = state["speed"] * math.cos(heading_rad) * TIME_STEP
            dy = state["speed"] * math.sin(heading_rad) * TIME_STEP
            state["x"] += dx
            state["y"] += dy

            row = {
                "timestamp": round(current_time, 2),
                "vehicle_id": vid,
                "x": round(state["x"], 2),
                "y": round(state["y"], 2),
                "speed": round(state["speed"], 2),
                "heading": round(state["heading"], 2),
                "attack_label": attack_label
            }
            rows.append(row)

        current_time += TIME_STEP

    return rows

# --- Save to CSV ---
def save_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"✅ Data saved to {path} ({len(rows)} rows)")

# --- Run ---
if __name__ == "__main__":
    dataset = simulate()
    save_csv(dataset, OUTPUT_PATH)
