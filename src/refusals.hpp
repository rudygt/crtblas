// Used by the LD_PRELOAD shim and the FlexiBLAS hook when crtblas refuses products.
#pragma once

#include "crtblas.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// A refused product costs almost as much as an accepted one, and the CPU then does all the work. After
// several refusals in a row, skip the GPU for the next 4 large products, then 8, and so on up to 64.
// An accepted product resets this. Not thread-safe: guard it with the lock around the GPU calls.
class Refusals {
public:
    bool skip() {
        if (skip_left_ == 0) return false;
        --skip_left_;
        return true;
    }

    void accepted() { streak_ = 0; }

    void refused(crtblas_status_t rc, uint32_t flags, crtblas_accuracy_t accuracy, const char *prefix) {
        if (rc != CRTBLAS_ERR_FALLBACK || flags == 0u) return; // an error, or too large: found without the GPU
        if (++streak_ < kFirst) return;
        skip_left_ = streak_ < kFirst + 4 ? 4u << (streak_ - kFirst) : 64u;
        if (noted_ || accuracy != CRTBLAS_ACCURACY_ACCURATE || !(flags & CRTBLAS_FLAG_SPREAD) ||
            (flags & CRTBLAS_FLAG_NONFINITE)) {
            return;
        }
        noted_ = true;
        const char *v = std::getenv("CRTBLAS_VERBOSE");
        if (v && std::strcmp(v, "0") == 0) return;
        std::fprintf(stderr,
                     "[%s] The last %u large products ran on the CPU: their entries differ too much in size for the "
                     "\"accurate\" mode.\n"
                     "[%s] CRTBLAS_ACCURACY=fast would run them on the GPU, but can lose digits in small results. See "
                     "docs/accuracy.md. CRTBLAS_VERBOSE=0 hides this message.\n",
                     prefix, kFirst, prefix);
    }

private:
    static constexpr unsigned kFirst = 4;
    unsigned streak_ = 0;    // refused products in a row
    unsigned skip_left_ = 0; // products that still go straight to the CPU
    bool noted_ = false;
};
