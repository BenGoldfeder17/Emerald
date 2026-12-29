#include "../common/suite_main.hpp"

int run_suffix_drafter_test();
int run_row_series_test();
int run_drawn_rows_test();
int run_controller_test();
int run_draft_policy_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("spec", {
        {"suffix_drafter", run_suffix_drafter_test},
        {"row_series", run_row_series_test},
        {"drawn_rows", run_drawn_rows_test},
        {"controller", run_controller_test},
        {"draft_policy", run_draft_policy_test},
    }, argc, argv);
}
