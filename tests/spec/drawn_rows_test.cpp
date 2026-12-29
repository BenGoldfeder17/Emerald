// tests/spec/drawn_rows_test.cpp - how the rows of a sampled window are drawn when tokens are refused (drawn_rows.hpp).
#include "basalt/spec/drawn_rows.hpp"

#include <cstdio>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-86s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void redraw_tests() {
    basalt::spec::RowRedraws again;
    const int first[] = {again.next(5), again.next(2), again.next(2), again.next(5), again.next(0)};
    check(first[0] == 1 && first[1] == 1 && first[2] == 2 && first[3] == 2 && first[4] == 1, "each row counts its own draws");
}

}  // namespace

int run_drawn_rows_test() {
    redraw_tests();
    std::printf("drawn rows tests: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
