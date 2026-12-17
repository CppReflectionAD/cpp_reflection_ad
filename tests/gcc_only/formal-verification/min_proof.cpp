// Proofs of min, written three ways, from function hooks (proof.hpp).
//
// The specification of min(a, b) = r:
//   r <= a  and  r <= b      r is no greater than either argument
//   r == a  or   r == b      r is one of the arguments
// Together they say r is the smaller argument. Each function below is proved
// to satisfy it for every pair of ints (pre is true), while compiling: the
// hook explores both branches of the ?: or the if, and for each one shows
// that the negation of the postcondition has no integer solution.
//
// -DBROKEN=1 swaps the comparison in min_ternary (it computes max), and
// -DBROKEN=2 makes min_if return a on both paths; each then fails to
// compile with "a result may not satisfy the postcondition".

#include <cstdio>
#include <meta>

#include "ast_print.hpp"
#include "proof.hpp"

#ifndef BROKEN
#define BROKEN 0
#endif

constexpr bool any([[maybe_unused]] int a, [[maybe_unused]] int b) {
  return true;
}
constexpr bool is_min(int a, int b, int r) {
  return r <= a && r <= b && (r == a || r == b);
}

[[=std::meta::hooks::function(proof::verify<^^any, ^^is_min>{}),
  =std::meta::hooks::function(ast::print)]]
int min_ternary(int a, int b) {
#if BROKEN == 1
  return a > b ? a : b;
#else
  return a < b ? a : b;
#endif
}

[[=std::meta::hooks::function(proof::verify<^^any, ^^is_min>{})]]
int min_if(int a, int b) {
  if (a <= b)
    return a;
#if BROKEN == 2
  return a;
#else
  return b;
#endif
}

// Three arguments, through a local whose value depends on a ?:.
constexpr bool any3([[maybe_unused]] int a, [[maybe_unused]] int b,
                    [[maybe_unused]] int c) {
  return true;
}
constexpr bool is_min3(int a, int b, int c, int r) {
  return r <= a && r <= b && r <= c && (r == a || r == b || r == c);
}

[[=std::meta::hooks::function(proof::verify<^^any3, ^^is_min3>{})]]
int min3(int a, int b, int c) {
  int m = a < b ? a : b;
  return m < c ? m : c;
}

int main() {
  std::puts(ast::text_of(^^min_ternary));
  std::printf("min_ternary(3, -7) = %d, min_if(3, -7) = %d, "
              "min3(4, 9, -2) = %d\n",
              min_ternary(3, -7), min_if(3, -7), min3(4, 9, -2));
}
