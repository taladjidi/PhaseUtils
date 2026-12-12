// The library's version and thread count (include/phaseutils_cpu.h).
#include "phaseutils_cpu.h"
#include "pool.h"

extern "C" {

int phaseutils_cpu_abi_version(void) { return PHASEUTILS_CPU_ABI_VERSION; }

int phaseutils_cpu_threads(void) { return phaseutils::pool::threads(); }

int phaseutils_cpu_set_threads(int threads) {
    return phaseutils::pool::set_threads(threads);
}

}  // extern "C"
