"""
BC Hacks FSAE EV - lift-and-coast strategy (team_submission.py)

test.py calls step(telemetry, track) at 10 Hz; it returns {"lift_cue": 0 or 1}.

Every decision the algorithm makes is driven by a value in PARAMS below.

The algorithm gives the driver a LIFT cue before braking zones, for two reasons:

1. Energy lift - the driver is fast and hard on the throttle between lift_start_m
   and lift_end_m before the braking zone: lifting here saves energy. An energy
   budget moves the start earlier when the battery is behind plan, later when ahead.
2. Coast cue - the driver is already (nearly) off the throttle on the approach
   (coast_cue_start_m -> coast_cue_end_m): the cue confirms "stay off the power".
   It costs no time, and gives the driver a clear cue before every corner.

Both cues are held steady until the brakes come on (no flicker), and are never
given while braking or in a corner tighter than 40 m (fixed rule, MIN_CORNER_M).

PARAMS holds the best values found so far; optimize.py rewrites them automatically
whenever it finds and verifies a better set (see the AUTO-TUNED line above PARAMS
for when, and its scores; every change is logged in params/history.jsonl).
The plain DEFAULT ALGORITHM from the challenge brief (lift 35 m -> 10 m before
every braking zone, nothing else; 42.53 / 85) is kept in params/default.json:
    python simulate.py --params params/default.json
Change the numbers here, or try values without editing via
simulate.py --set / --params, or search for better ones with optimize.py.
"""

LAP_M = 993.85
PACK_KWH = 5.04
MIN_CORNER_M = 40.0  # fixed: never cue in a corner tighter than this, whatever PARAMS say

# AUTO-TUNED by optimize.py 2026-11-28 23:13 | public 63.67/85 | stress 61.49/85 | HID 7.9/15 | objective 70.45
PARAMS = {
    # --- Where to lift ---------------------------------------------------------
    "lift_start_m": 26.98,     # start the cue this far before the braking zone (m)       [default 35]
    "lift_end_m": 19.27,       # stop the cue this far before the braking zone (m)        [default 10]
    "tight_corner_m": 42.67,   # never cue in a corner tighter than this radius (m; never below 40) [default 40]
    "min_speed_kmh": 66.35,    # only cue above this speed (km/h); 0 = any speed          [default 0]
    "min_throttle_pct": 38.44, # only start a cue if the driver is on at least this throttle (%) [default 0]

    # --- Hold the cue steady (anti-chatter) -----------------------------------
    "latch": False,            # once a cue starts, hold it until the brakes / lift_end_m

    # --- Coast cue: driver already off the throttle on the approach (free) -----
    "coast_cue": True,              # give the coast cue at all
    "coast_cue_start_m": 83.11,     # earliest distance before the braking zone (m)
    "coast_cue_end_m": 10.44,       # stop this far before the braking zone (m)
    "coast_cue_max_throttle_pct": 4.77,  # only start if throttle is at/below this (%)
    "coast_cue_release_pct": 18.64, # drop the cue if the driver goes back above this throttle (%)
    "coast_cue_min_speed_kmh": 55.27,    # only above this speed (km/h)
    "coast_cue_min_s": 0.74,        # only start if >= this many seconds of approach are left (s)
    "coast_cue_brake_clear_s": 0.09,     # only start if the brake has been off this long (s)

    # --- Energy budget: lift longer when the battery is behind plan -----------
    "target_soc_pct": 25.12,   # SoC we want to finish the stint with (%)                [default 5]
    "budget_gain_m": 12.54,    # extra lift metres per 1% of projected SoC shortfall; 0 = off [default 0]
    "lift_start_max_m": 69.63, # the budget can never start a lift earlier than this (m) [default 85]
    "lift_start_min_m": 20.00, # ...or later than this (m) when we are ahead of plan     [default 15]
    "budget_after_pct": 16.43,  # ignore the budget for the first N% of the stint (noisy start)

    # --- Voltage guard: lift early when the pack sags near the 392 V cutoff ---
    "v_guard_v": 405.61,         # if smoothed voltage is below this, use lift_start_max_m; 0 = off
    "v_filter_alpha": 0.21,    # voltage smoothing: weight of the newest sample (0-1)
}


def make_step(params=None):
    """Build a fresh step() function (with its own memory) from a set of params."""
    p = dict(PARAMS)
    if params:
        unknown = set(params) - set(PARAMS)
        if unknown:
            raise KeyError(f"unknown param(s): {sorted(unknown)}")
        p.update(params)

    # latched: None / "lift" / "coast"; last_brake_t: time the brake was last pressed (s)
    state = {"soc0": None, "dist0": None, "v_filt": None, "latched": None, "last_brake_t": -1e9}

    def lift_start_now(tel):
        """How far before the braking zone the lift starts, given the energy situation."""
        start = p["lift_start_m"]

        # Energy budget: project the finish SoC from consumption so far.
        if p["budget_gain_m"] > 0.0:
            stint_m = max(1.0, tel.get("total_laps", 22) * LAP_M)
            progress = (tel["total_distance_m"] - state["dist0"]) / stint_m
            if progress * 100.0 >= p["budget_after_pct"]:
                used = state["soc0"] - tel["soc_pct"]
                projected_final = state["soc0"] - used / max(progress, 1e-6)
                shortfall = p["target_soc_pct"] - projected_final   # >0 = behind plan
                start += p["budget_gain_m"] * shortfall
                start = min(p["lift_start_max_m"], max(p["lift_start_min_m"], start))

        # Voltage guard: battery is sagging close to the cutoff -> lift as early as allowed.
        if p["v_guard_v"] > 0.0 and state["v_filt"] < p["v_guard_v"]:
            start = p["lift_start_max_m"]
        return start

    def step(telemetry, track):
        if state["soc0"] is None:
            state["soc0"] = telemetry["soc_pct"]
            state["dist0"] = telemetry["total_distance_m"]
            state["v_filt"] = telemetry["bus_voltage_v"]
        a = p["v_filter_alpha"]
        state["v_filt"] = a * telemetry["bus_voltage_v"] + (1.0 - a) * state["v_filt"]

        d = track["dist_to_next_brake_m"]
        thr = telemetry["throttle_pct"]
        spd = telemetry["speed_kmh"]
        braking = telemetry["brake_pct"] > 0.0 or track["braking_zone"] == 1
        tight = track["corner_radius_m"] < max(MIN_CORNER_M, p["tight_corner_m"])

        if telemetry["brake_pct"] > 0.0:
            state["last_brake_t"] = telemetry["time_s"]

        # Hard stops: never cue while braking or in a tight corner.
        if braking or tight:
            state["latched"] = None
            return {"lift_cue": 0}

        # Holding an active cue until its end point (or, for the coast cue, until the
        # driver is clearly back on the power).
        kind = state["latched"]
        if kind == "lift" and p["latch"] and d >= p["lift_end_m"]:
            return {"lift_cue": 1}
        if kind == "coast" and d >= p["coast_cue_end_m"] and thr <= p["coast_cue_release_pct"]:
            return {"lift_cue": 1}
        state["latched"] = None

        # 1. Energy lift: fast and hard on the throttle, close to the braking zone.
        if (p["lift_end_m"] <= d <= lift_start_now(telemetry)
                and spd >= p["min_speed_kmh"] and thr >= p["min_throttle_pct"]):
            state["latched"] = "lift"
            return {"lift_cue": 1}

        # 2. Coast cue: already (nearly) off the throttle on the approach - and only when the
        #    driver has time to see it (brake released a moment ago, enough approach left),
        #    so it never blinks on for a fraction of a second between brake taps.
        time_left_s = (d - p["coast_cue_end_m"]) / max(spd / 3.6, 0.1)
        if (p["coast_cue"] and p["coast_cue_end_m"] <= d <= p["coast_cue_start_m"]
                and spd >= p["coast_cue_min_speed_kmh"] and thr <= p["coast_cue_max_throttle_pct"]
                and time_left_s >= p["coast_cue_min_s"]
                and telemetry["time_s"] - state["last_brake_t"] >= p["coast_cue_brake_clear_s"]):
            state["latched"] = "coast"
            return {"lift_cue": 1}

        return {"lift_cue": 0}

    return step


# test.py reloads this file for every scenario, so this starts fresh each time.
step = make_step()
