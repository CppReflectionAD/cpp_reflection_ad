// Does a body hook see a local's initializer as written?
//
// store_init_value runs cp_fully_fold_init on the initializer of a local
// while the declaration is parsed, unless the function is constexpr. That is
// before the hook runs at the end of the function, so in g the hook may see
// `int ax = ABS_EXPR <x>` (GCC folds `x < 0 ? -x : x` for int, not for
// double, where -0.0 makes it differ from fabs). -DCONSTEXPR makes g
// constexpr, which skips that folding.

#include <meta>

#include "ir.hpp"

inline constexpr auto record_tape = [](std::meta::info fn) consteval {
  return ir::build(fn);
};

[[=std::meta::hooks::function(record_tape)]]
#ifdef CONSTEXPR
constexpr
#endif
int g(int x) {
  int ax = x < 0 ? -x : x;
  return ax * 2;
}

static_assert(ir::tape_of(^^g).params == 1);

int main() { return g(-1) == 2 ? 0 : 1; }
