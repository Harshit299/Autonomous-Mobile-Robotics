#include <Arduino.h>

#define LIDAR_RX_PIN        16          // ESP32 TX
#define LIDAR_TX_PIN        17          // ESP32 RX
#define LIDAR_BAUD          1000000UL
#define MONITOR_BAUD        921600      // serial monitor baud rate

#define SEND_MOTOR_COMMAND  true        // send MOTOR_SPEED_CTRL before scanning
#define MOTOR_RPM           600         // 600 rpm = 10 Hz (S3 range: 10-20 Hz)

#define PRINT_SUMMARY       true        // one summary block per revolution
#define PRINT_POINTS        true        // also print individual points
#define POINT_DECIMATION    10         // print every Nth valid point

// Request commands
static const uint8_t CMD_STOP    = 0x25;
static const uint8_t CMD_RESET   = 0x40;
static const uint8_t CMD_SCAN    = 0x20;
static const uint8_t CMD_EXPRESS = 0x82;
static const uint8_t CMD_INFO    = 0x50;
static const uint8_t CMD_HEALTH  = 0x52;
static const uint8_t CMD_CONF    = 0x84;
static const uint8_t CMD_MOTOR   = 0xA8;

// Response data types
static const uint8_t ANS_INFO    = 0x04;
static const uint8_t ANS_HEALTH  = 0x06;
static const uint8_t ANS_CONF    = 0x20;
static const uint8_t ANS_STD     = 0x81;
static const uint8_t ANS_DENSE   = 0x85;

static const uint16_t ANGLE_FULL_Q6 = 360 * 64;   // 23040
static const size_t   DENSE_PKT_LEN = 84;
static const size_t   STD_PKT_LEN   = 5;

enum ScanFormat { FMT_NONE, FMT_DENSE, FMT_STANDARD };
static ScanFormat scanFormat = FMT_NONE;

// ---------------------- per-revolution stats ----------------------
struct RevStats {
  uint32_t total;
  uint32_t valid;
  uint32_t sum;
  uint16_t minD, maxD;
  float    minA, maxA;
  uint16_t sectorMin[8];
};
static RevStats rev;
static bool     revSynced     = false;   // true after first full revolution start
static uint32_t revNumber     = 0;
static uint32_t lastRevMicros = 0;
static uint32_t pointCounter  = 0;
static uint32_t goodPackets   = 0;
static uint32_t badPackets    = 0;
static uint32_t lastDataMs    = 0;

// previous dense packet (angles need the NEXT packet's start angle)
static bool     havePrev = false;
static uint16_t prevStartQ6 = 0;
static uint16_t prevDist[40];

// --------------------- low-level helpers ----------------------
static void drainRx(uint32_t maxMs, uint32_t quietMs = 30) {
  uint32_t start = millis(), lastRx = millis();
  while (millis() - start < maxMs && millis() - lastRx < quietMs) {
    while (Serial2.available()) { Serial2.read(); lastRx = millis(); }
    delay(1);
  }
}

static bool readExact(uint8_t *buf, size_t n, uint32_t timeoutMs) {
  size_t got = 0;
  uint32_t start = millis();
  while (got < n) {
    if (Serial2.available()) {
      buf[got++] = (uint8_t)Serial2.read();
    } else {
      if (millis() - start > timeoutMs) return false;
      delay(1);
    }
  }
  return true;
}

// Request: A5 | cmd | [size | payload... | checksum]
static void sendRequest(uint8_t cmd, const uint8_t *payload = nullptr, uint8_t len = 0) {
  uint8_t chk = 0xA5 ^ cmd;
  Serial2.write((uint8_t)0xA5);
  Serial2.write(cmd);
  if (len > 0) {
    Serial2.write(len);
    chk ^= len;
    for (uint8_t i = 0; i < len; i++) {
      Serial2.write(payload[i]);
      chk ^= payload[i];
    }
    Serial2.write(chk);
  }
  Serial2.flush();
}

// Response descriptor: A5 5A | length(30 bit) + sendMode(2 bit) | dataType
static bool readDescriptor(uint32_t &dataLen, uint8_t &sendMode, uint8_t &dataType, uint32_t timeoutMs) {
  uint32_t start = millis();
  uint8_t state = 0;
  while (millis() - start < timeoutMs) {
    if (!Serial2.available()) { delay(1); continue; }
    uint8_t b = (uint8_t)Serial2.read();
    if (state == 0) {
      if (b == 0xA5) state = 1;
    } else {
      if (b == 0x5A) {
        uint8_t d[5];
        if (!readExact(d, 5, 200)) return false;
        uint32_t v = (uint32_t)d[0] | ((uint32_t)d[1] << 8) | ((uint32_t)d[2] << 16) | ((uint32_t)d[3] << 24);
        dataLen  = v & 0x3FFFFFFFUL;
        sendMode = (uint8_t)(v >> 30);
        dataType = d[4];
        return true;
      }
      state = (b == 0xA5) ? 1 : 0;
    }
  }
  return false;
}

// -------------------- device queries ----------------------------
static bool getHealth(uint8_t &status, uint16_t &errCode) {
  sendRequest(CMD_HEALTH);
  uint32_t len; uint8_t mode, type;
  if (!readDescriptor(len, mode, type, 1000) || type != ANS_HEALTH || len != 3) return false;
  uint8_t d[3];
  if (!readExact(d, 3, 500)) return false;
  status  = d[0];
  errCode = (uint16_t)(d[1] | (d[2] << 8));
  return true;
}

static void printDeviceInfo() {
  sendRequest(CMD_INFO);
  uint32_t len; uint8_t mode, type;
  if (!readDescriptor(len, mode, type, 1000) || type != ANS_INFO || len != 20) {
    Serial.println("GET_INFO: no valid answer (continuing anyway)");
    return;
  }
  uint8_t d[20];
  if (!readExact(d, 20, 500)) {
    Serial.println("GET_INFO: timeout (continuing anyway)");
    return;
  }
  uint8_t major = d[0] >> 4, sub = d[0] & 0x0F;
  Serial.printf("Model ID: 0x%02X", d[0]);
  if (major >= 6) Serial.printf("  (decodes to S%uM%u)", major - 5, sub);
  Serial.printf("\nFirmware: %u.%02u   Hardware: %u\nSerial  : ", d[2], d[1], d[3]);
  for (int i = 0; i < 16; i++) Serial.printf("%02X", d[4 + i]);
  Serial.println();
}

// GET_LIDAR_CONF type 0x7C -> id of the recommended scan mode
static uint16_t getTypicalScanMode() {
  uint8_t payload[4] = {0x7C, 0x00, 0x00, 0x00};
  sendRequest(CMD_CONF, payload, 4);
  uint32_t len; uint8_t mode, type;
  if (!readDescriptor(len, mode, type, 1000) || type != ANS_CONF || len < 6 || len > 32) return 0;
  uint8_t d[32];
  if (!readExact(d, len, 500)) return 0;
  if (d[0] != 0x7C) return 0;
  return (uint16_t)(d[4] | (d[5] << 8));
}

// ---------------------- measurement processing ----------------------
static void resetStats() {
  rev.total = rev.valid = rev.sum = 0;
  rev.minD = 0xFFFF; rev.maxD = 0;
  rev.minA = rev.maxA = 0;
  for (int i = 0; i < 8; i++) rev.sectorMin[i] = 0xFFFF;
}

static void finishRevolution(uint32_t nowUs) {
  if (revSynced && PRINT_SUMMARY) {
    float dt  = (uint32_t)(nowUs - lastRevMicros) / 1e6f;
    float hz  = (dt > 0) ? 1.0f / dt : 0;
    revNumber++;
    Serial.printf("\n[Rev %lu] %.1f Hz (%.0f RPM) | points %lu, valid %lu | bad pkts %lu\n",
                  (unsigned long)revNumber, hz, hz * 60.0f,
                  (unsigned long)rev.total, (unsigned long)rev.valid, (unsigned long)badPackets);
    if (rev.valid > 0) {
      Serial.printf("  min %u mm @ %.1f deg | max %u mm @ %.1f deg | avg %lu mm\n",
                    rev.minD, rev.minA, rev.maxD, rev.maxA,
                    (unsigned long)(rev.sum / rev.valid));
      Serial.print("  closest per sector (mm):");
      for (int s = 0; s < 8; s++) {
        Serial.printf("  %d-%d:", s * 45, s * 45 + 45);
        if (rev.sectorMin[s] == 0xFFFF) Serial.print("---");
        else Serial.printf("%u", rev.sectorMin[s]);
      }
      Serial.println();
    } else {
      Serial.println("  no valid distance measurements in this revolution");
    }
  }
  revSynced = true;
  lastRevMicros = nowUs;
  resetStats();
}

static void addPoint(float angleDeg, uint16_t distMm) {
  rev.total++;
  if (distMm == 0) return;               // 0 = invalid measurement
  rev.valid++;
  rev.sum += distMm;
  if (distMm < rev.minD) { rev.minD = distMm; rev.minA = angleDeg; }
  if (distMm > rev.maxD) { rev.maxD = distMm; rev.maxA = angleDeg; }
  int s = (int)(angleDeg / 45.0f);
  if (s < 0) s = 0;
  if (s > 7) s = 7;
  if (distMm < rev.sectorMin[s]) rev.sectorMin[s] = distMm;

  if (PRINT_POINTS && POINT_DECIMATION > 0) {
    if ((++pointCounter % POINT_DECIMATION) == 0) {
      Serial.printf("P  angle=%7.2f deg   dist=%5u mm\n", angleDeg, distMm);
    }
  }
}

// Dense capsule: 84 bytes
//  [0] sync1(0xA)<<4 | chk[3:0]   [1] sync2(0x5)<<4 | chk[7:4]
//  [2..3] start_angle_q6 (bit15 = new-scan flag)   [4..83] 40 x u16 distance (mm)
// Angle of cabin i = start + AngleDiff(start, nextStart)/40 * i
static bool parseDense(const uint8_t *p) {
  uint8_t calc = 0;
  for (size_t i = 2; i < DENSE_PKT_LEN; i++) calc ^= p[i];
  uint8_t rx = (uint8_t)((p[0] & 0x0F) | ((p[1] & 0x0F) << 4));
  if (calc != rx) return false;

  uint16_t sa    = (uint16_t)(p[2] | (p[3] << 8));
  bool     isNew = (sa & 0x8000) != 0;
  uint16_t angQ6 = sa & 0x7FFF;
  if (angQ6 >= ANGLE_FULL_Q6) return false;

  if (havePrev) {
    int32_t diff = (int32_t)angQ6 - (int32_t)prevStartQ6;
    if (diff < 0) diff += ANGLE_FULL_Q6;
    if (diff < 30 * 64) {                       // sanity: lost packets give big jumps
      for (int i = 0; i < 40; i++) {
        float a = ((float)prevStartQ6 + (float)diff * i / 40.0f) / 64.0f;
        if (a >= 360.0f) a -= 360.0f;
        addPoint(a, prevDist[i]);
      }
    }
  }
  if (isNew) finishRevolution(micros());

  prevStartQ6 = angQ6;
  for (int i = 0; i < 40; i++) prevDist[i] = (uint16_t)(p[4 + 2 * i] | (p[5 + 2 * i] << 8));
  havePrev = true;
  return true;
}

// Legacy standard sample: 5 bytes
//  [0] quality<<2 | !S<<1 | S   [1] angle[6:0]<<1 | C(1)   [2] angle[14:7]
//  [3..4] distance_q2
static bool parseStandard(const uint8_t *p) {
  bool s  = p[0] & 0x01;
  bool ns = (p[0] >> 1) & 0x01;
  if (s == ns || !(p[1] & 0x01)) return false;
  uint16_t angQ6  = (uint16_t)((p[1] >> 1) | (p[2] << 7));
  uint16_t distQ2 = (uint16_t)(p[3] | (p[4] << 8));
  if (s) finishRevolution(micros());
  addPoint(angQ6 / 64.0f, distQ2 >> 2);
  return true;
}

static bool headerLooksValid(const uint8_t *b, size_t n) {
  if (scanFormat == FMT_DENSE) {
    if (n >= 1 && (b[0] >> 4) != 0xA) return false;
    if (n >= 2 && (b[1] >> 4) != 0x5) return false;
    if (n >= 4 && (((b[2] | (b[3] << 8)) & 0x7FFF) >= ANGLE_FULL_Q6)) return false;
  } else {
    if (n >= 1 && ((b[0] & 1) == ((b[0] >> 1) & 1))) return false;
    if (n >= 2 && !(b[1] & 1)) return false;
  }
  return true;
}

// Byte-stream reader with automatic re-synchronisation
static void pollLidar() {
  static uint8_t buf[DENSE_PKT_LEN];
  static size_t idx = 0;
  static ScanFormat lastFmt = FMT_NONE;
  if (lastFmt != scanFormat) { idx = 0; lastFmt = scanFormat; }
  const size_t pktLen = (scanFormat == FMT_DENSE) ? DENSE_PKT_LEN : STD_PKT_LEN;

  while (Serial2.available()) {
    buf[idx++] = (uint8_t)Serial2.read();
    lastDataMs = millis();
    for (;;) {
      while (idx > 0 && !headerLooksValid(buf, idx)) {
        memmove(buf, buf + 1, idx - 1);
        idx--;
      }
      if (idx < pktLen) break;
      bool ok = (scanFormat == FMT_DENSE) ? parseDense(buf) : parseStandard(buf);
      if (ok) { goodPackets++; idx = 0; break; }
      badPackets++;
      havePrev = false;                  // lost data: don't interpolate across the gap
      memmove(buf, buf + 1, idx - 1);
      idx--;
    }
  }
}

// -------------------- start-up sequence ------------------------
static bool startScanSequence() {
  scanFormat = FMT_NONE;
  havePrev = false;
  revSynced = false;
  resetStats();

  // leave any running scan
  sendRequest(CMD_STOP);
  delay(20);
  drainRx(400);

  // health check
  uint8_t status; uint16_t err;
  if (!getHealth(status, err)) {
    Serial.println("ERROR: no answer to GET_HEALTH.");
    Serial.println("  Check: TX/RX crossed, common GND, 5 V supply, UART pins, 1 Mbaud.");
    return false;
  }
  const char *names[] = {"Good", "Warning", "ERROR (protection stop)"};
  Serial.printf("Health: %s (error code 0x%04X)\n", names[status > 2 ? 2 : status], err);
  if (status == 2) {
    Serial.println("Sending RESET ...");
    sendRequest(CMD_RESET);
    delay(1000);
    drainRx(500);
    if (!getHealth(status, err) || status == 2) {
      Serial.println("ERROR: lidar still in protection stop. Power-cycle it.");
      return false;
    }
  }

  // device info
  printDeviceInfo();

  // motor speed
  if (SEND_MOTOR_COMMAND) {
    uint8_t pl[2] = { (uint8_t)(MOTOR_RPM & 0xFF), (uint8_t)(MOTOR_RPM >> 8) };
    sendRequest(CMD_MOTOR, pl, 2);
    Serial.printf("Motor speed set to %u RPM\n", (unsigned)MOTOR_RPM);
    delay(1000);                         // let the motor spin up
  }

  // recommended scan mode
  drainRx(100);
  uint16_t scanMode = getTypicalScanMode();
  Serial.printf("Typical scan mode id: %u\n", scanMode);
  drainRx(100);

  // start dense express scan
  uint8_t pl[5] = { (uint8_t)scanMode, 0, 0, 0, 0 };
  sendRequest(CMD_EXPRESS, pl, 5);
  uint32_t len; uint8_t sm, type = 0;
  bool gotDesc = readDescriptor(len, sm, type, 3000);
  if (gotDesc && type == ANS_DENSE && len == DENSE_PKT_LEN) {
    scanFormat = FMT_DENSE;
    Serial.println("Scanning: DENSE express mode (~32000 samples/s)");
  } else {
    if (gotDesc) Serial.printf("Express scan answered with type 0x%02X, len %lu - not dense.\n", type, (unsigned long)len);
    else         Serial.println("No answer to express scan request.");
    Serial.println("Falling back to legacy standard SCAN (lower sample rate) ...");
    sendRequest(CMD_STOP);
    delay(20);
    drainRx(300);
    sendRequest(CMD_SCAN);
    if (readDescriptor(len, sm, type, 3000) && type == ANS_STD && len == STD_PKT_LEN) {
      scanFormat = FMT_STANDARD;
      Serial.println("Scanning: STANDARD mode");
    } else {
      Serial.println("ERROR: lidar did not start scanning.");
      return false;
    }
  }
  lastDataMs = millis();
  return true;
}


void setup() {
  Serial.begin(MONITOR_BAUD);
  delay(500);
  Serial.println("\n=== RPLIDAR S3 on ESP32 ===");

  Serial2.setRxBufferSize(16384);        // must be set before begin()
  Serial2.begin(LIDAR_BAUD, SERIAL_8N1, LIDAR_RX_PIN, LIDAR_TX_PIN);
  delay(300);

  if (!startScanSequence()) {
    Serial.println("Start-up failed - will retry in a few seconds.");
  }
  lastDataMs = millis();
}

void loop() {
  if (scanFormat != FMT_NONE) pollLidar();

  if (millis() - lastDataMs > 3000) {    // watchdog: no data -> restart
    Serial.println("No lidar data for 3 s - restarting scan ...");
    startScanSequence();
    lastDataMs = millis();
  }
}