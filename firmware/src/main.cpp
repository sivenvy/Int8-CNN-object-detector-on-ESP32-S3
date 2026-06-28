// M0 phase B — USB CDC throughput benchmark (TinyUSB, native USB port).
//
//   Serial  = USB CDC (native USB) -> data + control channel
//   Serial0 = UART0 (CP2102 / COM4) -> debug log
//
// Protocol (host -> device on the CDC channel):
//   'R' + uint32_le N : RX bench. Device reads N bytes, replies "RES RX <n> <us>"
//   'T' + uint32_le N : TX bench. Device writes N bytes, replies "RES TX <n> <us>"
// Throughput is measured on-device with micros() (authoritative).

#include <Arduino.h>

static const size_t SCRATCH = 65536;
static uint8_t scratch[SCRATCH];

static uint32_t read_u32() {
  uint8_t b[4];
  size_t got = 0;
  uint32_t t0 = millis();
  while (got < 4 && (millis() - t0) < 5000) {
    if (Serial.available()) b[got++] = (uint8_t)Serial.read();
  }
  return (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
         ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static void do_rx(uint32_t n) {
  uint32_t got = 0, t_start = 0, t_idle = millis();
  bool started = false;
  while (got < n) {
    size_t want = n - got; if (want > SCRATCH) want = SCRATCH;
    size_t r = Serial.read(scratch, want);  // bulk read (NOT readBytes — that's byte-at-a-time)
    if (r > 0) {
      if (!started) { t_start = micros(); started = true; }
      got += r; t_idle = millis();
    } else if (millis() - t_idle > 5000) {
      break;  // safety timeout
    }
  }
  uint32_t us = micros() - t_start;
  Serial0.printf("[dev] RX got=%u us=%u\n", got, us);
  Serial.printf("RES RX %u %u\n", got, us);
  Serial.flush();
}

static void do_tx(uint32_t n) {
  for (size_t i = 0; i < SCRATCH; i++) scratch[i] = (uint8_t)i;
  uint32_t sent = 0, t_start = micros();
  while (sent < n) {
    uint32_t chunk = n - sent; if (chunk > SCRATCH) chunk = SCRATCH;
    sent += Serial.write(scratch, chunk);
  }
  Serial.flush();
  uint32_t us = micros() - t_start;
  Serial0.printf("[dev] TX sent=%u us=%u\n", sent, us);
  Serial.printf("RES TX %u %u\n", sent, us);
  Serial.flush();
}

void setup() {
  Serial0.begin(115200);   // UART0 -> COM4 debug
  Serial.setRxBufferSize(65536);  // default is tiny (256B); enlarge for bulk RX
  Serial.begin();          // USB CDC (native USB) -> data
  Serial.setTimeout(2000);
  delay(200);
  Serial0.println("[dev] USB CDC throughput bench ready");
}

void loop() {
  if (Serial.available()) {
    int c = Serial.read();
    if (c == 'R') do_rx(read_u32());
    else if (c == 'T') do_tx(read_u32());
  }
}
