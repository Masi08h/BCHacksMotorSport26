// wheel_receiver.ino - ESP32 / ESP32-S3 sketch: the physical steering-wheel cue.
//
// visualskinky.py sends one line per update over USB serial (115200 baud), whenever the
// wheel changes and every 0.5 s otherwise:
//   lap,lap_distance_m,cum_energy_kwh,soc_pct,power,brake,coast,buzzer_freq_hz,warn\n
//   e.g.  3,412.5,0.861,88.2,1,0,0,1050,0     (power / brake / coast: which state is on)
// and this sketch shows it on the wheel:
//   POWER (go):  blue LED on
//   COAST:       blue and red LEDs on
//   BRAKE:       red LED on, buzzer sounding while braking
//   warn: 0 = none, 1 = low battery (< 5 % SoC), 2 = voltage near the 392 V cutoff
//         -> lights WARN_LED_PIN steadily if you wire one (set it below; -1 = no warning LED).
//
// Board: ESP32-S3 (Arduino IDE: "ESP32S3 Dev Module", USB CDC On Boot: Enabled).
// SET THE PINS BELOW to match your wiring. The buzzer is a passive one, driven with tone().

const int BLUE_LED_PIN = 5;   // on for POWER and COAST
const int RED_LED_PIN = 6;    // on for COAST and BRAKE
const int BUZZER_PIN = 4;     // passive buzzer: sounds while braking
const int WARN_LED_PIN = -1;  // optional low-battery LED pin, -1 = none

const unsigned long LINK_TIMEOUT_MS = 2000;  // no line for this long -> everything off (safe)

String buf;
unsigned long lastLineMs = 0;
int lastFreq = -1;  // tone currently playing (-1 = silent)

void setLeds(bool blue, bool red, int warn) {
  digitalWrite(BLUE_LED_PIN, blue ? HIGH : LOW);
  digitalWrite(RED_LED_PIN, red ? HIGH : LOW);
  if (WARN_LED_PIN >= 0) digitalWrite(WARN_LED_PIN, warn > 0 ? HIGH : LOW);
}

void setBuzzer(int freq) {
  if (freq > 0) {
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
  bool power = f[4].toInt() != 0;
  bool brake = f[5].toInt() != 0;
  bool coast = f[6].toInt() != 0;
  int freq = f[7].toInt();
  int warn = n >= 9 ? f[8].toInt() : 0;

  setLeds(power || coast, brake || coast, warn);  // blue = go / coast, red = coast / brake
  setBuzzer(brake ? freq : 0);                    // buzzer only while braking
  lastLineMs = millis();

  // Echo back (visualskinky.py counts these and shows "ESP32 ... ack" on screen).
  Serial.print("ACK lap ");
  Serial.print(f[0]);
  Serial.print(" soc ");
  Serial.print(f[3]);
  Serial.println(brake ? " BRAKE" : (coast ? " COAST" : (power ? " POWER" : " OFF")));
}

void setup() {
  pinMode(BLUE_LED_PIN, OUTPUT);
  pinMode(RED_LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  if (WARN_LED_PIN >= 0) pinMode(WARN_LED_PIN, OUTPUT);
  setLeds(false, false, 0);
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
    setLeds(false, false, 0);  // laptop stopped sending: go quiet
    setBuzzer(0);
    lastLineMs = 0;
  }
}
