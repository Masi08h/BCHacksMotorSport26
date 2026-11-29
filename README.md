# BCHacksMotorSport26
FSAE EV lift-and-coast energy strategy, simulator replay and live HMI for BC Hacks 2026.

How it works: the **algorithm** decides coast or go every 0.1 s -> the judges' **test.py**
simulates the 22 laps with those decisions -> it is **scored** (/85) -> **visualskinky.py**
replays the simulated laps with the score on screen.

| File | What it is |
| --- | --- |
| `team_submission.py` | The algorithm. `step(telemetry, track)` -> `{"lift_cue": 0/1}`. All behaviour comes from `PARAMS`, which `optimize.py` updates automatically. The plain default algorithm is in `params/default.json`. |
| `optimize.py` | Overnight optimizer (Optuna). Finds better `PARAMS`, writes the best into `team_submission.py`, refreshes the simulated laps. |
| `simulate.py` | Runs the algorithm through test.py's simulator, prints the score, saves laps + scores to `sim_laps/`. |
| `visualskinky.py` | Cockpit visualiser: replays `sim_laps/` with score panel, coast zones on the minimap, low-battery warning. |
| `test.py` | The organisers' judging harness, unmodified. |
| `firmware/wheel_receiver/wheel_receiver.ino` | ESP32 sketch: the physical wheel (LEDs + buzzer) that mirrors the on-screen wheel. |
| `data/` | `track.csv`, the 5 public datasets, and the 3 HID test laps in `data/hid/`. |
| `params/` | `default.json`, `best.json` (current best), `history.jsonl` (every adopted improvement). |

## Everyday use

```
python visualskinky.py          # watch the current algorithm (re-simulates first if PARAMS changed)
python simulate.py              # just print the score and refresh sim_laps/
python test.py --strategy team_submission.py --data-dir data   # exactly what the judges run
```

Visualiser keys: **1-5 / Tab** dataset, **<- / ->** previous / next lap, **Space** pause,
**[ / ]** slower / faster (1x = real time), **P / O** force POWER / COAST, **C** back to the strategy,
**Esc** quit.

## Live HMI judging

The judges stream a single-lap CSV row by row into `step()` and watch the display react.
Live mode does exactly that, at 1x real time (10 rows/s):

```
python visualskinky.py --live data/hid/hid_test_1_nominal_push.csv     # pre-flight check
python visualskinky.py --live hid_judging_single_lap.csv               # the judges' file, on the day
```

* Every row goes through the real `step()` from `team_submission.py` exactly once, in order
  (the file is loaded fresh, the way test.py loads it); the cue on the wheel is that row's answer.
* The panel shows rows fed, rows skipped, `step()` time and slow frames (system integration).
* The low-battery / voltage banner is smoothed and held for 3 s, so noisy voltage cannot make it flicker.
* **1-9 / Tab** switches between the CSVs in the same folder; the lap loops with a fresh `step()`.

## Overnight optimization

```
python optimize.py --hours 8
```

* Uses all but 2 CPU cores and keeps the PC awake while running.
* Every try is scored on the 5 public datasets **and** 9 Monte Carlo stress variants (weaker battery,
  sensor noise) that stand in for the judges' hidden test.
* Each new best that passes every safety gate is written straight into `PARAMS` in
  `team_submission.py` (and `params/best.json`, `params/history.jsonl`).
* Stop any time with **Ctrl+C** or by creating a file named `STOP` in this folder. Run the same command
  again to resume - every try is saved in `optuna/journal.log`. `--fresh` starts a new search.
* When it stops it re-runs `simulate.py`, so the visualiser shows the new best straight away.

Try values by hand without editing any file:

```
python simulate.py --set lift_start_m=60 budget_gain_m=8 --save-params params/try1.json
python simulate.py --params params/try1.json
```

## ESP32 steering wheel

`visualskinky.py` mirrors the on-screen wheel to an ESP32 over USB, in every mode (replay and `--live`):

| Wheel | Blue LED (GPIO 5) | Red LED (GPIO 6) |
| --- | --- | --- |
| POWER (go) | on | off |
| COAST | off | off |
| BRAKE | off | on |

The passive buzzer (GPIO 4) gives one short beep every time the state switches.
Optional warning LED (`WARN_LED_PIN`): on when the battery is below 5 % or the voltage is near the 392 V cutoff.
Tested on an ESP32-S3 (board "ESP32S3 Dev Module", USB CDC On Boot: Enabled).

1. Open `firmware/wheel_receiver/wheel_receiver.ino` in the Arduino IDE, check `BLUE_LED_PIN`, `RED_LED_PIN`,
   `BUZZER_PIN` (and `WARN_LED_PIN` if you have one) match your wiring, and flash it.
2. Plug the ESP32 in and run the visualiser as usual - the ESP32 is found automatically:
   ```
   python visualskinky.py --live data/hid/hid_test_1_nominal_push.csv
   ```
   `--port COM3` picks the port by hand, `--no-serial` runs screen only. The bottom-left panel shows
   `ESP32: COM3 (N ack)` - the ack count goes up as the board confirms each update.

The link sends `lap,lap_distance_m,cum_energy_kwh,soc_pct,blue,red,coast,freq,warn` at 115200 baud on every
change and every 0.5 s; the board switches everything off if it hears nothing for 2 s. If the cable is pulled,
the visualiser carries on screen-only. Needs `pip install pyserial`.
