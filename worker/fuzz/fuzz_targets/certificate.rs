#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| dscp_worker::fuzzing::certificate(data));
