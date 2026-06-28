// M4 — end-to-end pipeline firmware.
//
// Receives 96×96×1 ROI frames from PC via USB CDC (native port, Serial),
// runs v1 detector forward pass, returns detection result.
// Debug log goes to Serial0 (UART, COM4).
//
// ── Packet protocol ──────────────────────────────────────────────────────────
// PC → ESP  (ROI frame):
//   [0xA5][0x5A][TYPE=0x01][ROI_ID 1B][LEN 4B LE][PAYLOAD LEN B][CRC16 2B LE]
//
// ESP → PC  (detection result, 11 bytes):
//   [0xA5][0x5A][TYPE=0x02][ROI_ID 1B][cx 2B LE][cy 2B LE][conf 1B][CRC16 2B LE]
//
// ESP → PC  (heartbeat, 6 bytes):
//   [0xA5][0x5A][TYPE=0x00][ROI_ID=0][CRC16 2B LE]
//
// CRC covers all bytes from [0xA5] up to (not including) the CRC field.
// ─────────────────────────────────────────────────────────────────────────────

#include <Arduino.h>
#include "../../reference/detector.h"
#include "../../reference/crc16.h"

#define FRAME_BYTES 49152  // 384 × 128 × 1

static int8_t frame_buf[FRAME_BYTES];

// ── CRC helpers ───────────────────────────────────────────────────────────────

// Continue an existing CRC over more data (same poly/params as crc16_ccitt).
static uint16_t crc_continue(uint16_t crc, const uint8_t* data, int len) {
    while (len--) {
        crc ^= (uint16_t)(*data++) << 8;
        for (int i = 0; i < 8; ++i)
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
    return crc;
}

// ── packet builders ───────────────────────────────────────────────────────────

static void send_result(uint8_t roi_id, const DetResult& r) {
    uint8_t p[11];
    p[0] = 0xA5; p[1] = 0x5A; p[2] = 0x02; p[3] = roi_id;
    p[4] = (uint8_t)(r.cx & 0xFF); p[5] = (uint8_t)(r.cx >> 8);
    p[6] = (uint8_t)(r.cy & 0xFF); p[7] = (uint8_t)(r.cy >> 8);
    p[8] = (uint8_t)r.conf;
    uint16_t crc = crc16_ccitt(p, 9);
    p[9]  = (uint8_t)(crc & 0xFF);
    p[10] = (uint8_t)(crc >> 8);
    Serial.write(p, 11);
    Serial.flush();
}

static void send_heartbeat() {
    uint8_t p[6] = {0xA5, 0x5A, 0x00, 0x00, 0, 0};
    uint16_t crc = crc16_ccitt(p, 4);
    p[4] = (uint8_t)(crc & 0xFF);
    p[5] = (uint8_t)(crc >> 8);
    Serial.write(p, 6);
    Serial.flush();
}

// ── frame receiver state machine ──────────────────────────────────────────────

enum RxState { S_MAGIC0, S_MAGIC1, S_TYPE, S_ROI,
               S_LEN0, S_LEN1, S_LEN2, S_LEN3,
               S_PAYLOAD, S_CRC0, S_CRC1 };

static RxState  rx_state    = S_MAGIC0;
static uint8_t  rx_type, rx_roi, rx_crc_lo;
static uint32_t rx_len, rx_got;

static void rx_reset() { rx_state = S_MAGIC0; rx_got = 0; }

static void rx_byte(uint8_t b) {
    switch (rx_state) {
    case S_MAGIC0: if (b == 0xA5) rx_state = S_MAGIC1; break;
    case S_MAGIC1: if (b == 0x5A) rx_state = S_TYPE; else rx_reset(); break;
    case S_TYPE:   rx_type = b; rx_state = S_ROI; break;
    case S_ROI:    rx_roi  = b;
        // heartbeat from PC: no length/payload, jump straight to CRC
        rx_state = (rx_type == 0x00) ? S_CRC0 : S_LEN0;
        rx_len = 0; rx_got = 0;
        break;
    case S_LEN0: rx_len  =  b;                     rx_state = S_LEN1; break;
    case S_LEN1: rx_len |= (uint32_t)b <<  8;      rx_state = S_LEN2; break;
    case S_LEN2: rx_len |= (uint32_t)b << 16;      rx_state = S_LEN3; break;
    case S_LEN3: rx_len |= (uint32_t)b << 24; rx_got = 0; rx_state = S_PAYLOAD; break;
    case S_PAYLOAD:
        if (rx_got < FRAME_BYTES) frame_buf[rx_got] = (int8_t)b;
        if (++rx_got >= rx_len) rx_state = S_CRC0;
        break;
    case S_CRC0: rx_crc_lo = b; rx_state = S_CRC1; break;
    case S_CRC1: {
        // Verify CRC over header (8 bytes) + payload
        uint8_t hdr[8] = {
            0xA5, 0x5A, rx_type, rx_roi,
            (uint8_t) rx_len,        (uint8_t)(rx_len >> 8),
            (uint8_t)(rx_len >> 16), (uint8_t)(rx_len >> 24)
        };
        uint16_t crc = crc16_ccitt(hdr, rx_type == 0x00 ? 4 : 8);
        if (rx_type != 0x00 && rx_got > 0)
            crc = crc_continue(crc, (uint8_t*)frame_buf, (int)rx_got);
        uint16_t got = (uint16_t)rx_crc_lo | ((uint16_t)b << 8);

        if (crc == got) {
            if (rx_type == 0x00) {
                send_heartbeat();
            } else if (rx_type == 0x01 && rx_len == FRAME_BYTES) {
                uint32_t t0 = micros();
                DetResult r = detector_run(frame_buf);
                uint32_t us = micros() - t0;
                send_result(rx_roi, r);
                Serial0.printf("[det] roi=%u  cx=%3d cy=%3d  conf=%d  %uus\n",
                               rx_roi, r.cx, r.cy, (int)r.conf, us);
            } else {
                Serial0.printf("[m4] unknown type=%02x len=%u\n", rx_type, rx_len);
            }
        } else {
            Serial0.printf("[m4] CRC FAIL got=%04x exp=%04x type=%02x\n", got, crc, rx_type);
        }
        rx_reset();
        break;
    }
    }
}

// ── Arduino entry points ──────────────────────────────────────────────────────

void setup() {
    Serial0.begin(115200);
    Serial.setRxBufferSize(16384);
    Serial.begin();
    delay(1000);
    Serial0.println("\n=== M4: embedded detection pipeline ready ===");
    send_heartbeat();
}

void loop() {
    static uint8_t rx[512];
    int n = Serial.read(rx, sizeof(rx));
    for (int i = 0; i < n; ++i) rx_byte(rx[i]);
}
