// shared.h — the interface both modules and main agree on.
//
// Node<E, T> is a class template keyed by a std::meta::info that reflects an
// *expression* inside model()'s body. Each partial specialization is declared
// here and defined in exactly one module, so the only thing tying a call in
// main to its definition is the mangled name of Node<E, T>::eval, and that
// name has to spell out the expression reflection E. When the definition and
// the call are compiled by different compilers, they must mangle E the same
// way, or the program doesn't link.

#ifndef XC_SHARED_H
#define XC_SHARED_H

#include <meta>

// The function whose body is reflected. It's inline, so every module sees the
// same definition, and so the same expressions.
inline double model(double x, double y) { return x * y + x; }

namespace xc {

// The value of fn's last statement, a return statement.
consteval std::meta::info returned(std::meta::info fn) {
  auto stmts = std::meta::statements_of(std::meta::body_of(fn));
  return std::meta::return_operand_of(stmts[stmts.size() - 1]);
}

// `x * y + x`: a compound expression.
inline constexpr std::meta::info kSum = returned(^^model);
// The right operand of that `+`, `x`: an id-expression.
inline constexpr std::meta::info kX = std::meta::operands_of(kSum)[1];

// Evaluates the reflected expression E for model's arguments x and y.
template <std::meta::info E, class T> struct Node; // only the specializations

template <class T> struct Node<kX, T> {
  static T eval(T x, T y);
};

template <class T> struct Node<kSum, T> {
  static T eval(T x, T y);
};

template <double, class T> struct WorkingNode;

template <class T> struct WorkingNode<0.0, T> {
  static T eval(T x, T y);
};

} // namespace xc

#endif
