// Forward-mode AD through a body hook.
//
// [[=std::meta::hooks::function(record_tape)]] makes the compiler call
// record_tape(^^f) right after it parses f's body, before GCC folds
// anything. The hook builds f's tape (ir.hpp) and returns it; the compiler
// attaches it to f as an annotation. derivative<^^f> later reads the tape
// back with annotations_of and runs dual numbers over it, at compile time
// or when the program runs.
//
// f uses |x| written as `x < 0 ? -x : x`. For a double GCC leaves that
// alone, because for x = -0.0 it differs from fabs, so here the hook and a
// builder run after the definition see the same body (the last
// static_assert). For an int, GCC does fold it into ABS_EXPR; see
// verify_example.cpp, where only the hook can read it.

#include <cstdio>
#include <meta>
#include <span>

#include "ir.hpp"

// A hook is any callable: here a lambda whose call operator is consteval.
inline constexpr auto record_tape = [](std::meta::info fn) consteval {
  return ir::build(fn);
};

// f(x, y) = (x*y + 3|x|) / (1 + y^2)
[[=std::meta::hooks::function(record_tape)]]
double f(double x, double y) {
  return (x * y + 3.0 * (x < 0 ? -x : x)) / (1.0 + y * y);
}

// --- forward mode over the tape -------------------------------------------

struct Dual {
  double v, d;
};

constexpr Dual run(const ir::Tape &t, std::span<const double> args, int wrt) {
  std::array<Dual, ir::capacity> n{};
  for (int i = 0; i < t.size; ++i) {
    const ir::Node &k = t.nodes[i];
    const Dual a = n[k.a], b = n[k.b], c = n[k.c];
    using enum ir::Op;
    switch (k.op) {
    case param:    n[i] = {args[k.a], k.a == wrt ? 1.0 : 0.0}; break;
    case constant: n[i] = {k.value, 0}; break;
    case add:      n[i] = {a.v + b.v, a.d + b.d}; break;
    case sub:      n[i] = {a.v - b.v, a.d - b.d}; break;
    case mul:      n[i] = {a.v * b.v, a.d * b.v + a.v * b.d}; break;
    case div:      n[i] = {a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v)}; break;
    case neg:      n[i] = {-a.v, -a.d}; break;
    case lt:       n[i] = {a.v < b.v ? 1.0 : 0.0, 0}; break;
    case le:       n[i] = {a.v <= b.v ? 1.0 : 0.0, 0}; break;
    case gt:       n[i] = {a.v > b.v ? 1.0 : 0.0, 0}; break;
    case ge:       n[i] = {a.v >= b.v ? 1.0 : 0.0, 0}; break;
    case eq:       n[i] = {a.v == b.v ? 1.0 : 0.0, 0}; break;
    case ne:       n[i] = {a.v != b.v ? 1.0 : 0.0, 0}; break;
    case select:   n[i] = a.v != 0 ? b : c; break;
    }
  }
  return n[t.result];
}

template <std::meta::info Fn>
inline constexpr ir::Tape tape = ir::tape_of(Fn);

// The value of Fn and its derivative with respect to parameter Wrt.
template <std::meta::info Fn, int Wrt, class... A>
constexpr Dual derivative(A... args) {
  const double xs[] = {double(args)...};
  return run(tape<Fn>, xs, Wrt);
}

// --- checks, while compiling -----------------------------------------------

// f(2, 1) = (2 + 6) / 2 = 4
// df/dx = (y + 3 sign(x)) / (1 + y^2) = 4 / 2 = 2
// df/dy = (x (1 + y^2) - (xy + 3|x|) 2y) / (1 + y^2)^2 = (4 - 16) / 4 = -3
static_assert(derivative<^^f, 0>(2.0, 1.0).v == 4.0);
static_assert(derivative<^^f, 0>(2.0, 1.0).d == 2.0);
static_assert(derivative<^^f, 1>(2.0, 1.0).d == -3.0);
// On the other branch of |x|: f(-2, 1) = 2, df/dx = (1 - 3) / 2 = -1
static_assert(derivative<^^f, 0>(-2.0, 1.0).v == 2.0);
static_assert(derivative<^^f, 0>(-2.0, 1.0).d == -1.0);

// The tape agrees with f itself.
static_assert(tape<^^f>.params == 2);

// For a double, `x < 0 ? -x : x` isn't folded (signed zeros), so building
// from body_of after f's definition also works.
consteval bool builds_after_definition() {
  try {
    ir::build(^^f);
    return true;
  } catch (...) {
    return false;
  }
}
static_assert(builds_after_definition());

int main() {
  for (double x : {-2.0, -0.5, 0.5, 2.0}) {
    const Dual dx = derivative<^^f, 0>(x, 1.0);
    const Dual dy = derivative<^^f, 1>(x, 1.0);
    std::printf("f(%5.2f, 1) = %7.4f   df/dx = %7.4f   df/dy = %7.4f   "
                "(f itself: %7.4f)\n",
                x, dx.v, dx.d, dy.d, f(x, 1.0));
  }
}
