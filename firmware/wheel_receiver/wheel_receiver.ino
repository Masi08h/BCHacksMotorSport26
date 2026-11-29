// wheel_receiver.ino - ESP32 / ESP32-S3 sketch: the physical steering-wheel cue.
//
// visualskinky.py sends one line per update over USB serial (115200 baud), whenever the
// wheel changes and every 0.5 s otherwise:
//   lap,lap_distance_m,cum_energy_kwh,soc_pct,blue_led,red_led,buzzer_on,buzzer_freq_hz,warn\n
//   e.g.  3,412.5,0.861,88.2,0,1,1,1050,0
// and this sketch shows exactly what the on-screen wheel shows:
//   POWER: blue LED on,  red LED off, buzzer off
//   COAST: blue LED off, red LED on,  buzzer on (1050 Hz)
//   BRAKE: everything off
//   warn:  0 = none, 1 = low battery (< 5 % SoC), 2 = voltage near the 392 V cutoff
//          -> lights WARN_LED_PIN steadily if you wire one (set it below; -1 = no warning LED).
// (The 9th field is optional, so the older 8-field lines still work.)
//
// SET THE PINS BELOW to match your board's wiring before flashing.
// Buzzer: a passive buzzer driven with tone(); for an active buzzer, replace tone()/noTone()
// with digitalWrite(BUZZER_PIN, HIGH/LOW).

const int BLUE_LED_PIN = 4;   // <-- change to your wiring
const int RED_LED_PIN = 5;    // <-- change to your wiring
const int BUZZER_PIN = 6;     // <-- change to your wiring
const int WARN_LED_PIN = -1;  // <-- optional low-battery LED pin, -1 = none

const unsigned long LINK_TIMEOUT_MS = 2000;  // no line for this long -> everything off (safe)

String buf;
unsigned long lastLineMs = 0;
int lastFreq = -1;

void setWheel(bool blue, bool red, bool buzz, int freq, int warn) {
  digitalWrite(BLUE_LED_PIN, blue ? HIGH : LOW);
  digitalWrite(RED_LED_PIN, red ? HIGH : LOW);
  if (WARN_LED_PIN >= 0) digitalWrite(WARN_LED_PIN, warn > 0 ? HIGH : LOW);
  if (buzz && freq > 0) {
    if (freq != lastFreq) {
      tone(BUZZER_PIN, freq);
      lastFreq = freq;
    }
  } else if (lastFreq != -1) {
    noTone(BUZZER_PIN);
    lastFreq = -1;
  }
}

void handleLine(const String &line) {
  // Split on commas: 8 fields required, a 9th (warn) optional.
  String f[9];
  int n = 0, start = 0;
  for (int i = 0; i <= (int)line.length() && n < 9; i++) {
    if (i == (int)line.length() || line[i] == ',') {
      f[n++] = line.substring(start, i);
      start = i + 1;
    }
  }
  if (n < 8) {
    Serial.print("ERR expected 8 or 9 fields, got ");
    Serial.println(n);
    return;
  }
  bool blue = f[4].toInt() != 0;
  bool red = f[5].toInt() != 0;
  bool buzz = f[6].toInt() != 0;
  int freq = f[7].toInt();
  int warn = n >= 9 ? f[8].toInt() : 0;
  setWheel(blue, red, buzz, freq, warn);
  lastLineMs = millis();
  // Echo back (visualskinky.py counts these and shows "ESP32 ... acks" on screen).
  Serial.print("ACK lap ");
  Serial.print(f[0]);
  Serial.print(" soc ");
  Serial.print(f[3]);
  Serial.println(red ? " COAST" : (blue ? " POWER" : " BRAKE"));
}

void setup() {
  pinMode(BLUE_LED_PIN, OUTPUT);
  pinMode(RED_LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  if (WARN_LED_PIN >= 0) pinMode(WARN_LED_PIN, OUTPUT);
  setWheel(false, false, false, 0, 0);
  Serial.begin(115200);
  buf.reserve(96);
}

void loop() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      buf.trim();
      if (buf.length()) handleLine(buf);
      buf = "";
    } else if (buf.length() < 95) {
      buf += c;
    }
  }
  if (lastLineMs && millis() - lastLineMs > LINK_TIMEOUT_MS) {
    setWheel(false, false, false, 0, 0);  // laptop stopped sending: go quiet
    lastLineMs = 0;
  }
}
