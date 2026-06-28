// M2 — on-device bit-exact verification.
// Calls run_tests() (defined in reference/tests/test_conv.cpp, compiled as conv_reference lib).
// Output goes to Serial0 (UART, COM4). Expected final line: "PASS N/N"
#include <Arduino.h>

extern void run_tests();

void setup() {
    Serial0.begin(115200);
    delay(1200);
    Serial0.println("\n=== M2: on-device bit-exact verification ===");
    run_tests();
    Serial0.println("=== done ===");
}

void loop() {
    delay(60000);
}
