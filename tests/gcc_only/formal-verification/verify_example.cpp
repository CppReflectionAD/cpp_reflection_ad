// Compile-time verification through a body hook.
//
// [[=std::meta::hooks::function(no_overflow{...})]] makes the compiler call
// the hook on the function's body as written, before GCC folds it. The hook
// builds the tape (ir.hpp) and proves, by interval analysis, that for every
// input in the given ranges:
//   - no + - * or unary - in the function overflows int, and
//   - the result lies in [post_lo, post_hi].
// It returns false otherwise, and the compiler rejects the function: the
// proof is part of compiling it.
//
// The analysis refines a branch of `c ? a : b` by its condition when c
// compares a value with a constant, so it knows that in `x < 0 ? -x : x`
// the -x only runs for x <= -1. Without that, |x| would be [-1000, 1000]
// rather than [0, 1000].
//
// -DBROKEN widens the range by one, past the point where x*x fits in int,
// and the function no longer compiles.

#include <algorithm>
#include <climits>
#include <cstdio>
#include <meta>
#include <optional>

#include "ir.hpp"

struct Range {
  long long lo, hi;
};

struct no_overflow {
  std::array<Range, 4> params; // one per parameter
  Range post;

  struct refinement {
    int node;
    Range r;
  };

  static consteval bool fits(Range r) {
    return INT_MIN <= r.lo && r.hi <= INT_MAX;
  }
  static consteval long long min4(long long a, long long b, long long c,
                                  long long d) {
    return std::min(std::min(a, b), std::min(c, d));
  }
  static consteval long long max4(long long a, long long b, long long c,
                                  long long d) {
    return std::max(std::max(a, b), std::max(c, d));
  }

  // The range of node i, given what the branches taken so far imply.
  consteval Range eval(const ir::Tape &t, int i,
                       std::vector<refinement> &known, bool &ok) const {
    for (std::size_t k = known.size(); k-- > 0;)
      if (known[k].node == i)
        return known[k].r;
    const ir::Node &n = t.nodes[i];
    using enum ir::Op;
    auto arith = [&](Range r) {
      if (!fits(r))
        ok = false; // this operation can overflow
      return r;
    };
    switch (n.op) {
    case param:
      return params[n.a];
    case constant:
      return {(long long)n.value, (long long)n.value};
    case add: {
      Range a = eval(t, n.a, known, ok), b = eval(t, n.b, known, ok);
      return arith({a.lo + b.lo, a.hi + b.hi});
    }
    case sub: {
      Range a = eval(t, n.a, known, ok), b = eval(t, n.b, known, ok);
      return arith({a.lo - b.hi, a.hi - b.lo});
    }
    case mul: {
      Range a = eval(t, n.a, known, ok), b = eval(t, n.b, known, ok);
      return arith({min4(a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi),
                    max4(a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)});
    }
    case neg: {
      Range a = eval(t, n.a, known, ok);
      return arith({-a.hi, -a.lo});
    }
    case div:
      throw "no_overflow: division isn't supported";
    case lt: case le: case gt: case ge: case eq: case ne: {
      eval(t, n.a, known, ok);
      eval(t, n.b, known, ok);
      return {0, 1};
    }
    case select:
      return eval_select(t, n, known, ok);
    }
    throw "no_overflow: unknown node";
  }

  // c ? a : b, where c may be `v OP k` with k a constant: then v is refined
  // in each branch, and a branch that can't be taken isn't evaluated.
  consteval Range eval_select(const ir::Tape &t, const ir::Node &n,
                              std::vector<refinement> &known,
                              bool &ok) const {
    const ir::Node &c = t.nodes[n.a];
    eval(t, n.a, known, ok);
    std::optional<Range> on_true, on_false; // v's range in each branch
    int v = -1;
    if (c.op >= ir::Op::lt && c.op <= ir::Op::ge &&
        t.nodes[c.b].op == ir::Op::constant) {
      v = c.a;
      const Range r = eval(t, v, known, ok);
      const long long k = (long long)t.nodes[c.b].value;
      using enum ir::Op;
      Range yes = r, no = r; // v's range where the condition is true / false
      switch (c.op) {
      case lt: yes.hi = std::min(r.hi, k - 1); no.lo = std::max(r.lo, k); break;
      case le: yes.hi = std::min(r.hi, k); no.lo = std::max(r.lo, k + 1); break;
      case gt: yes.lo = std::max(r.lo, k + 1); no.hi = std::min(r.hi, k); break;
      case ge: yes.lo = std::max(r.lo, k); no.hi = std::min(r.hi, k - 1); break;
      default: break;
      }
      if (yes.lo <= yes.hi) on_true = yes;
      if (no.lo <= no.hi) on_false = no;
    } else {
      on_true = on_false = Range{};
    }
    auto branch = [&](int node, std::optional<Range> refined) {
      if (v >= 0)
        known.push_back({v, *refined});
      Range r = eval(t, node, known, ok);
      if (v >= 0)
        known.pop_back();
      return r;
    };
    if (on_true && !on_false)
      return branch(n.b, on_true);
    if (on_false && !on_true)
      return branch(n.c, on_false);
    const Range a = branch(n.b, on_true), b = branch(n.c, on_false);
    return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)};
  }

  consteval bool operator()(std::meta::info fn) const {
    const ir::Tape t = ir::build(fn);
    std::vector<refinement> known;
    bool ok = true;
    const Range r = eval(t, t.result, known, ok);
    return ok && post.lo <= r.lo && r.hi <= post.hi;
  }
};

#ifndef BROKEN
inline constexpr long long limit = 46340; // 46340^2 = 2147395600 <= INT_MAX
#else
inline constexpr long long limit = 46341; // 46341^2 = 2147488281 >  INT_MAX
#endif

// |x|^2, for every x in [-limit, limit]: no overflow, and the result is in
// [0, INT_MAX].
[[=std::meta::hooks::function(no_overflow{{{{-limit, limit}}}, {0, INT_MAX}})]]
int square_abs(int x) {
  return (x < 0 ? -x : x) * (x < 0 ? -x : x);
}

// A clamp to [0, 255] of a + b, for a, b in [-1000, 1000]: no overflow, and
// the result is in [0, 255].
[[=std::meta::hooks::function(no_overflow{{{{-1000, 1000}, {-1000, 1000}}}, {0, 255}})]]
int clamp_sum(int a, int b) {
  return a + b < 0 ? 0 : (a + b > 255 ? 255 : a + b);
}

// The hook was needed: once square_abs is defined, GCC has folded
// `x < 0 ? -x : x` (on int) into ABS_EXPR, which reflection can't name, so
// building its tape from body_of now fails.
consteval bool builds_after_definition() {
  try {
    ir::build(^^square_abs);
    return true;
  } catch (...) {
    return false;
  }
}
static_assert(!builds_after_definition());

int main() {
  std::printf("square_abs(-46340) = %d\n", square_abs(-46340));
  std::printf("clamp_sum(300, -10) = %d, clamp_sum(-5, 2) = %d\n",
              clamp_sum(300, -10), clamp_sum(-5, 2));
}
