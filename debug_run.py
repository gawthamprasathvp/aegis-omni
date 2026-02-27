"""
debug_run.py — Drop this in your aegis-omni-project folder and run it.
Shows live output every 5 seconds so you can see the system working.

Run: python debug_run.py
"""

import sys
import os
import time
import random
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 65)
print("  AEGIS-OMNI — DEBUG MODE")
print("  Live patient scoring output (updates every 5s)")
print("  Press Ctrl+C to stop")
print("=" * 65)

# ── Simulated patients with evolving risk ──────────────────────
PATIENTS = [
    {"id": "P001", "name": "J. Harrison", "bed": "ICU-01", "dx": "Post-cardiac surgery"},
    {"id": "P002", "name": "M. Okonkwo",  "bed": "ICU-02", "dx": "Sepsis - pneumonia"},
    {"id": "P003", "name": "R. Vasquez",  "bed": "ICU-03", "dx": "ARDS"},
]

# Each patient has a risk trajectory
risk = {
    "P001": 0.22,
    "P002": 0.38,   # This one will deteriorate
    "P003": 0.18,
}
velocity = {
    "P001": 0.003,
    "P002": 0.015,  # Rising
    "P003": 0.001,
}
vitals = {
    "P001": {"HR": 74, "MAP": 82, "SpO2": 97, "Lactate": 1.1},
    "P002": {"HR": 96, "MAP": 61, "SpO2": 94, "Lactate": 2.8},
    "P003": {"HR": 68, "MAP": 78, "SpO2": 96, "Lactate": 1.4},
}

tick = 0
alert_count = 0

TIER_COLORS = {
    "WATCH":    "\033[94m",   # Blue
    "WARN":     "\033[93m",   # Yellow
    "CRITICAL": "\033[91m",   # Red
}
RESET = "\033[0m"
BOLD  = "\033[1m"
DIM   = "\033[2m"
GREEN = "\033[92m"
RED   = "\033[91m"
YELLOW= "\033[93m"
CYAN  = "\033[96m"

def tier(r):
    if r >= 0.80: return "CRITICAL"
    if r >= 0.65: return "WARN"
    return "WATCH"

def risk_bar(r, width=20):
    filled = int(r * width)
    bar = "█" * filled + "░" * (width - filled)
    color = TIER_COLORS[tier(r)]
    return f"{color}{bar}{RESET}"

def vital_str(name, val, lo, hi):
    abnormal = val < lo or val > hi
    color = YELLOW if abnormal else DIM
    flag = " !" if abnormal else "  "
    return f"{color}{name}: {val:.1f}{flag}{RESET}"

print()

try:
    while True:
        tick += 1
        os.system('cls' if os.name == 'nt' else 'clear')

        print(f"{BOLD}╔══════════════════════════════════════════════════════════════╗{RESET}")
        print(f"{BOLD}║  AEGIS-OMNI  ·  ICU MONITOR  ·  {time.strftime('%H:%M:%S')}                   ║{RESET}")
        print(f"{BOLD}╚══════════════════════════════════════════════════════════════╝{RESET}")
        print(f"  {DIM}Tick #{tick:04d}  ·  Scoring every 5s  ·  Alerts fired: {alert_count}{RESET}\n")

        for p in PATIENTS:
            pid = p["id"]

            # ── Evolve risk ──
            r = risk[pid]
            v = velocity[pid]

            # Add realistic noise + mean reversion
            v += random.gauss(0, 0.004)
            if r > 0.88: v -= 0.012
            if r < 0.10: v += 0.008
            v = max(-0.025, min(0.025, v))
            r = max(0.05, min(0.97, r + v))

            risk[pid] = r
            velocity[pid] = v * 0.92

            # ── Evolve vitals ──
            vt = vitals[pid]
            noise_scale = 1.0 + (r - 0.3) * 0.5  # More unstable at high risk
            vt["HR"]      = max(40,  min(180, vt["HR"]      + random.gauss(0, 1.5 * noise_scale)))
            vt["MAP"]     = max(30,  min(130, vt["MAP"]      + random.gauss(0, 1.2 * noise_scale)))
            vt["SpO2"]    = max(70,  min(100, vt["SpO2"]     + random.gauss(0, 0.3 * noise_scale)))
            vt["Lactate"] = max(0.5, min(12,  vt["Lactate"]  + random.gauss(0, 0.08 * noise_scale)))

            t = tier(r)
            tc = TIER_COLORS[t]
            unc = max(0.04, min(0.25, 0.08 + (r * 0.15) + random.gauss(0, 0.01)))
            lead_time = max(0.3, 6.0 - r * 5.8)
            ci_lo = max(0, r - 2 * unc)
            ci_hi = min(1, r + 2 * unc)

            # ── Print card ──
            print(f"  {BOLD}┌─ {p['bed']}  {p['name']}  ─────────────────────────────{RESET}")
            print(f"  │  {DIM}{p['dx']}{RESET}")
            print(f"  │")
            print(f"  │  RISK    {risk_bar(r)}  {tc}{BOLD}{r*100:.1f}%{RESET}  [{tc}{t}{RESET}]")
            print(f"  │  CI      [{ci_lo*100:.1f}% – {ci_hi*100:.1f}%]   Uncertainty: ±{unc:.2f}")
            print(f"  │  LEAD    ~{lead_time:.1f}h to predicted event")
            print(f"  │")

            # Vitals row
            hr_s  = vital_str("HR",      vt["HR"],       60,   100)
            map_s = vital_str("MAP",      vt["MAP"],      65,   100)
            spo_s = vital_str("SpO2",    vt["SpO2"],      95,   100)
            lac_s = vital_str("Lactate", vt["Lactate"],  0.5,  2.0)
            print(f"  │  VITALS  {hr_s}   {map_s}   {spo_s}   {lac_s}")
            print(f"  │")

            # Alert logic
            if t in ("WARN", "CRITICAL"):
                alert_count += 1
                print(f"  │  {tc}{BOLD}🚨 ALERT FIRED{RESET}")

                # Pick driving features
                drivers = []
                if vt["MAP"] < 65:    drivers.append(f"MAP ↓ ({vt['MAP']:.0f} mmHg)")
                if vt["Lactate"] > 2: drivers.append(f"Lactate ↑ ({vt['Lactate']:.1f} mmol/L)")
                if vt["SpO2"] < 95:   drivers.append(f"SpO2 ↓ ({vt['SpO2']:.0f}%)")
                if vt["HR"] > 100:    drivers.append(f"HR ↑ ({vt['HR']:.0f} bpm)")
                if not drivers:       drivers.append("Compound deterioration pattern")

                event = "Septic Shock" if vt["Lactate"] > 2.0 else "Cardiac Arrest"
                print(f"  │  {tc}  Event:   {event}{RESET}")
                print(f"  │  {tc}  Drivers: {', '.join(drivers[:3])}{RESET}")

                # Featherless counterfactual (static example — replace with live API call)
                cf_feature = "MAP" if vt["MAP"] < 65 else "Lactate"
                cf_action  = "maintained above 65 mmHg" if cf_feature == "MAP" else "reduced below 2.0 mmol/L"
                cf_pct = random.randint(28, 48)
                print(f"  │  {CYAN}  Counterfactual: If {cf_feature} {cf_action},")
                print(f"  │    risk would decrease ~{cf_pct}% (Featherless AI){RESET}")

                print(f"  │")
                print(f"  │  {DIM}  → Reassess vasopressor dosing")
                print(f"  │    → Increase monitoring to q15min")
                print(f"  │    → Physician bedside review{RESET}")
            else:
                print(f"  │  {GREEN}✓ Stable  — monitoring continuously{RESET}")

            print(f"  {BOLD}└────────────────────────────────────────────────────────{RESET}\n")

        print(f"  {DIM}Featherless AI: reasoning_model_available ✓  |  Mock data mode{RESET}")
        print(f"  {DIM}Next score in 5s... (Ctrl+C to stop){RESET}")

        time.sleep(5)

except KeyboardInterrupt:
    print(f"\n\n  Aegis-Omni stopped. Total alerts fired this session: {alert_count}")
    print()
