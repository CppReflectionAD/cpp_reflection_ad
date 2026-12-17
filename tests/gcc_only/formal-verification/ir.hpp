// ir.hpp — build a small IR of a function body from reflection, for use in a
// [[=std::meta::hooks::function(h)]] (a function hook: the prototype in the
// GCC fork's body-hook branch).
//
// A hook runs when the compiler has parsed a function's body and before it
// folds anything, so body_of sees the body as written: `x < 0 ? -x : x`
// is still a conditional operator, not GCC's ABS_EXPR.
//
// The IR is a tape: nodes in evaluation order, each naming its operands by
// index, so one forward pass evaluates it. It has a fixed capacity, so that
// it is a structural type: a hook can return it, the compiler stores it as
// an annotation of the function, and annotations_of finds it later.
//
// Supported: parameters, literals, local declarations with an initializer,
// a final return, + - * / (binary and unary), comparisons and ?:.
// Identical subexpressions share one node.
// Anything else throws, so an unsupported body fails to compile.

#ifndef BODY_HOOK_IR_HPP
#define BODY_HOOK_IR_HPP

#include <array>
#include <meta>
#include <string_view>
#include <vector>

namespace ir {

namespace m = std::meta;

enum class Op : int {
  param,    // a = parameter index
  constant, // value
  add, sub, mul, div, neg,
  lt, le, gt, ge, eq, ne,
  select, // a ? b : c
};

struct Node {
  Op op;
  int a, b, c; // operand indices (or the parameter index for Op::param)
  double value; // for Op::constant
};

inline constexpr int capacity = 64;

struct Tape { // structural: public members of structural types only
  std::array<Node, capacity> nodes;
  int size;
  int result;
  int params;
};

namespace detail {

struct binding {
  std::string_view name;
  int node;
};

struct builder {
  std::vector<Node> nodes;
  std::vector<binding> env; // parameters, then locals in order

  // Reuses an identical node, so that every occurrence of `a + b` is one
  // node: the expressions have no side effects, and an analysis that learns
  // something about one occurrence (e.g. from a condition) knows it for all.
  consteval int add(Node n) {
    if (n.op != Op::param)
      for (std::size_t i = 0; i < nodes.size(); ++i) {
        const Node &k = nodes[i];
        if (k.op == n.op && k.a == n.a && k.b == n.b && k.c == n.c &&
            k.value == n.value)
          return int(i);
      }
    if (nodes.size() == capacity)
      throw "ir: function too large for the tape";
    nodes.push_back(n);
    return int(nodes.size()) - 1;
  }
  consteval int lookup(std::string_view name) const {
    for (std::size_t i = env.size(); i-- > 0;)
      if (env[i].name == name)
        return env[i].node;
    throw "ir: unknown name";
  }
};

consteval m::info strip(m::info e) {
  while (m::is_conversion(e))
    e = m::operands_of(e).front();
  return e;
}

consteval double literal_value(m::info e) {
  const m::info v = m::constant_of(e);
  const m::info t = m::remove_cv(m::type_of(v));
  if (t == ^^double)
    return m::extract<double>(v);
  if (t == ^^float)
    return m::extract<float>(v);
  if (t == ^^int)
    return m::extract<int>(v);
  if (t == ^^long)
    return double(m::extract<long>(v));
  if (t == ^^bool)
    return m::extract<bool>(v) ? 1.0 : 0.0;
  throw "ir: unsupported literal type";
}

consteval int expr(builder &b, m::info e) {
  e = strip(e);
  if (m::is_literal(e))
    return b.add({Op::constant, 0, 0, 0, literal_value(e)});
  if (m::is_id_expression(e))
    return b.lookup(m::identifier_of(m::declaration_of(e)));
  if (m::is_conditional_operator(e)) {
    const int c = expr(b, m::condition_of(e));
    const int t = expr(b, m::true_expression_of(e));
    const int f = expr(b, m::false_expression_of(e));
    return b.add({Op::select, c, t, f, 0});
  }
  if (m::is_operator_expression(e)) {
    using enum m::operators;
    const m::operators op = m::expression_operator_of(e);
    const std::vector<m::info> ops = m::operands_of(e);
    if (ops.size() == 1) {
      const int x = expr(b, ops[0]);
      if (op == op_minus)
        return b.add({Op::neg, x, 0, 0, 0});
      if (op == op_plus)
        return x;
      throw "ir: unsupported unary operator";
    }
    if (ops.size() == 2) {
      const int x = expr(b, ops[0]);
      const int y = expr(b, ops[1]);
      Op k;
      if (op == op_plus) k = Op::add;
      else if (op == op_minus) k = Op::sub;
      else if (op == op_star) k = Op::mul;
      else if (op == op_slash) k = Op::div;
      else if (op == op_less) k = Op::lt;
      else if (op == op_less_equals) k = Op::le;
      else if (op == op_greater) k = Op::gt;
      else if (op == op_greater_equals) k = Op::ge;
      else if (op == op_equals_equals) k = Op::eq;
      else if (op == op_exclamation_equals) k = Op::ne;
      else throw "ir: unsupported binary operator";
      return b.add({k, x, y, 0, 0});
    }
  }
  throw "ir: unsupported expression";
}

} // namespace detail

// The tape of FN's body. Meant to be called from a body hook, while the body
// is still as written; called later, it sees what GCC folded.
consteval Tape build(m::info fn) {
  detail::builder b;
  int nparams = 0;
  for (m::info p : m::parameters_of(fn)) {
    const int node = b.add({Op::param, nparams++, 0, 0, 0});
    b.env.push_back({m::identifier_of(p), node});
  }
  int result = -1;
  for (m::info st : m::statements_of(m::body_of(fn))) {
    if (result >= 0)
      throw "ir: statement after return";
    if (m::is_declaration_statement(st)) {
      for (m::info var : m::declarators_of(st)) {
        const m::info init = m::initializer_of(var);
        if (init == m::info{})
          throw "ir: a declaration needs an initializer";
        b.env.push_back({m::identifier_of(var), detail::expr(b, init)});
      }
    } else if (m::is_return_statement(st)) {
      result = detail::expr(b, m::return_operand_of(st));
    } else {
      throw "ir: unsupported statement";
    }
  }
  if (result < 0)
    throw "ir: no return statement";
  Tape t{};
  for (std::size_t i = 0; i < b.nodes.size(); ++i)
    t.nodes[i] = b.nodes[i];
  t.size = int(b.nodes.size());
  t.result = result;
  t.params = nparams;
  return t;
}

// The tape a body hook attached to FN as an annotation.
consteval Tape tape_of(m::info fn) {
  const auto found = m::annotations_of_with_type(fn, ^^Tape);
  if (found.size() != 1)
    throw "ir: function has no tape; is it marked [[=std::meta::hooks::function(...)]]?";
  return m::extract<Tape>(found[0]);
}

} // namespace ir

#endif
