// The thread pool of libphaseutils_cpu: no OpenMP runtime in the library. Python
// sets its size through phaseutils_cpu_set_threads in include/phaseutils_cpu.h.
#pragma once

#include <cstddef>

namespace phaseutils::pool {

// One unit of work: called once per index in [0, count), on some thread.
using Task = void (*)(void *context, std::size_t index);

// Blocks of at most per_block items that count items make: a parallel_for's count.
inline std::size_t blocks(std::size_t count, std::size_t per_block) {
    return count / per_block + (count % per_block != 0);
}

// Runs task(context, i) for every i in [0, count) on the pool and the caller,
// indices taken from an atomic counter. A call from inside a task runs
// serially; calls from outside wait for each other. Tasks must not throw.
// Returns PHASEUTILS_CPU_OK, or PHASEUTILS_CPU_NO_THREADS if the threads could
// not be made (nothing ran).
int parallel_for(std::size_t count, Task task, void *context);

// Threads a parallel_for runs on, the caller included: at least 1.
int threads();

// Sets that count, applied at the next parallel_for. 0, or -1 if threads < 1.
int set_threads(int threads);

}  // namespace phaseutils::pool

