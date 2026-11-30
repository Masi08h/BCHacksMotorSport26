// Steering-wheel cue for the ESP32-S3, driven by visualskinky.py over USB serial (115200 baud).
//
// One line per change, repeated every 0.5 s as a keep-alive:
//   lap,lap_distance_m,cum_energy_kwh,soc_pct,power,brake,coast,buzzer_freq_hz[,warn]
//
//   POWER  blue
//   COAST  blue + red
//   BRAKE  red, buzzer on while braking
//   warn   0 none, 1 SoC < 5 %, 2 voltage near the 392 V cutoff (lights WARN_LED_PIN if wired)
//
// Arduino IDE: "ESP32S3 Dev Module" with USB CDC On Boot enabled, otherwise Serial is not the USB port.

const int BLUE_LED_PIN = 5;
const int RED_LED_PIN = 6;
const int BUZZER_PIN = 4;     // passive buzzer, needs tone()
const int WARN_LED_PIN = -1;  // -1 = not wired

// If the laptop stops sending (crash, cable pulled) don't leave a stale cue on the wheel.
const unsigned long LINK_TIMEOUT_MS = 2000;

String buf;
unsigned long lastLineMs = 0;
int lastFreq = -1;  // -1 = silent; avoids restarting tone() on every keep-alive line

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
  int warn = n >= 9 ? f[8].toInt() : 0;

  setLeds(power || coast, brake || coast, warn);
  setBuzzer(brake ? f[7].toInt() : 0);
  lastLineMs = millis();

  // visualskinky.py counts these ACKs and shows them on screen as link health.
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
    } else if (buf.length() < 95) {  // drop runaway lines instead of growing the heap
      buf += c;
    }
  }
  if (lastLineMs && millis() - lastLineMs > LINK_TIMEOUT_MS) {
    setLeds(false, false, 0);
    setBuzzer(0);
    lastLineMs = 0;
  }
}
