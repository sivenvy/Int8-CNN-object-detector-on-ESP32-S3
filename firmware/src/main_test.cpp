// M2 — on-device bit-exact verification.
//
// conv_reference library (lib_deps) compiles conv_int8.cpp → defines conv2d_int8/depthwise_conv2d_int8.
// test_conv.cpp is #include'd here (not a separate library source) so run_tests() lands in this TU.
// Nested includes in test_conv.cpp resolve relative to reference/tests/ per the C standard.
//
// Expected output on Serial0 (COM4): "PASS N/N"
#include <Arduino.h>
#include "../../reference/tests/test_conv.cpp"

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
