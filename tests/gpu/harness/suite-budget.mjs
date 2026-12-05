// A226: A221 run 2 on an A6000 with the watchdog took 05:01:30 to 06:01:37.
// Allow 50% over those 3,607 seconds, rounded up to the next whole second.
const FULL_GPU_SUITE_TIMEOUT_MS = 5_411_000;
const FILTERED_GPU_SUITE_TIMEOUT_MS = 55 * 60 * 1000;

export function gpuSuiteTimeoutMs(filter) {
    return filter ? FILTERED_GPU_SUITE_TIMEOUT_MS : FULL_GPU_SUITE_TIMEOUT_MS;
}
