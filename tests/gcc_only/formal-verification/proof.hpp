// proof.hpp — prove a small integer function correct from a function hook:
//
//   [[=std::meta::hooks::function(proof::verify<^^pre, ^^post>{})]]
//   int f(int a, int b) { ... }
//
// pre takes f's parameters and post those and then the result, with the
// same names as f's; each is one `return` of a condition built from
// comparisons, &&, || and !. For every input that satisfies pre, the hook
// proves that f returns, that its result satisfies post, and that no + - *
// in f overflows f's return type. If it can't, it throws a message naming
// what failed and f doesn't compile.
//
// The body may declare locals, return, and branch with if/else and ?:,
// over + - and multiplication by a constant (a product of two variables is
// treated as an unknown of its own).
//
// How:
// - Symbolic execution: each path through f has a condition (a formula) and
//   an environment; a value that depends on a ?: is a list of (condition,
//   linear expression) pairs. A return records the path's condition and the
//   value.
// - For each return: pre ∧ path ∧ ¬post must have no integer solution. The
//   formula is put in disjunctive normal form, and each conjunction of
//   linear inequalities is refuted by Fourier–Motzkin elimination with
//   integer tightening. That is sound: "proved" is a proof, while a failure
//   may only mean the method is too weak.

#ifndef BODY_HOOK_PROOF_HPP
#define BODY_HOOK_PROOF_HPP

#include <array>
#include <climits>
#include <meta>
#include <string>
#include <string_view>
#include <vector>

namespace proof {

namespace m = std::meta;
using i128 = __int128;
inline constexpr int max_atoms = 16;

// --- linear expressions: sum(a[i] * atom[i]) + c -------------------------

struct Lin {
  std::array<i128, max_atoms> a{};
  i128 c = 0;
};

consteval Lin konst(i128 v) {
  Lin l;
  l.c = v;
  return l;
}
consteval Lin combine(Lin x, const Lin &y, i128 s) { // x + s*y
  for (int i = 0; i < max_atoms; ++i)
    x.a[i] += s * y.a[i];
  x.c += s * y.c;
  return x;
}
consteval Lin scale(const Lin &x, i128 s) { return combine(konst(0), x, s); }
consteval bool is_const(const Lin &x) {
  for (i128 v : x.a)
    if (v != 0)
      return false;
  return true;
}
consteval int single_atom(const Lin &x) { // x is exactly 1*atom, or -1
  int found = -1;
  for (int i = 0; i < max_atoms; ++i)
    if (x.a[i] == 1 && found < 0)
      found = i;
    else if (x.a[i] != 0)
      return -1;
  return x.c == 0 ? found : -1;
}

// --- Fourier–Motzkin over the integers -----------------------------------

consteval i128 abs128(i128 v) { return v < 0 ? -v : v; }
consteval i128 gcd128(i128 a, i128 b) {
  a = abs128(a), b = abs128(b);
  while (b != 0) {
    i128 t = a % b;
    a = b, b = t;
  }
  return a;
}
consteval i128 floor_div(i128 a, i128 b) { // b > 0
  i128 q = a / b;
  return (a % b != 0 && a < 0) ? q - 1 : q;
}
// For integers, g*e + c >= 0 is equivalent to e + floor(c/g) >= 0.
consteval Lin tighten(Lin x) {
  i128 g = 0;
  for (i128 v : x.a)
    g = gcd128(g, v);
  if (g > 1) {
    for (i128 &v : x.a)
      v /= g;
    x.c = floor_div(x.c, g);
  }
  return x;
}

// Whether the constraints, each >= 0, have no integer solution.
consteval bool infeasible(std::vector<Lin> cs) {
  for (int x = 0;; ++x) {
    for (Lin &l : cs) {
      l = tighten(l);
      if (is_const(l) && l.c < 0)
        return true;
    }
    if (x == max_atoms)
      return false;
    std::vector<Lin> pos, neg, next;
    for (const Lin &l : cs)
      (l.a[x] > 0 ? pos : l.a[x] < 0 ? neg : next).push_back(l);
    for (const Lin &p : pos)
      for (const Lin &n : neg)
        next.push_back(combine(scale(p, -n.a[x]), n, p.a[x]));
    if (next.size() > 4000)
      throw "proof: too many constraints";
    cs = std::move(next);
  }
}

// --- formulas, in negation normal form -----------------------------------

struct Formula {
  enum Kind { atom, conj, disj, top, bottom } kind;
  Lin lin; // atom: lin >= 0
  std::vector<Formula> kids;
};

consteval Formula f_true() { return {Formula::top, {}, {}}; }
consteval Formula f_false() { return {Formula::bottom, {}, {}}; }
consteval Formula f_atom(const Lin &l) {
  if (is_const(l))
    return l.c >= 0 ? f_true() : f_false();
  return {Formula::atom, l, {}};
}
consteval Formula f_and(const Formula &x, const Formula &y) {
  if (x.kind == Formula::bottom || y.kind == Formula::bottom) return f_false();
  if (x.kind == Formula::top) return y;
  if (y.kind == Formula::top) return x;
  return {Formula::conj, {}, {x, y}};
}
consteval Formula f_or(const Formula &x, const Formula &y) {
  if (x.kind == Formula::top || y.kind == Formula::top) return f_true();
  if (x.kind == Formula::bottom) return y;
  if (y.kind == Formula::bottom) return x;
  return {Formula::disj, {}, {x, y}};
}

// Disjunctive normal form: a list of conjunctions of constraints.
consteval std::vector<std::vector<Lin>> dnf(const Formula &f) {
  switch (f.kind) {
  case Formula::top: return {{}};
  case Formula::bottom: return {};
  case Formula::atom: return {{f.lin}};
  case Formula::disj: {
    auto r = dnf(f.kids[0]);
    for (auto &k : dnf(f.kids[1]))
      r.push_back(std::move(k));
    return r;
  }
  case Formula::conj: {
    std::vector<std::vector<Lin>> r;
    const auto a = dnf(f.kids[0]), b = dnf(f.kids[1]);
    for (const auto &x : a)
      for (const auto &y : b) {
        auto xy = x;
        xy.insert(xy.end(), y.begin(), y.end());
        r.push_back(std::move(xy));
      }
    if (r.size() > 4000)
      throw "proof: too many cases";
    return r;
  }
  }
  throw "proof: bad formula";
}

consteval bool unsatisfiable(const Formula &f) {
  for (const auto &cs : dnf(f))
    if (!infeasible(cs))
      return false;
  return true;
}

// --- reading C++ -----------------------------------------------------------

struct guarded {
  Formula guard;
  Lin value;
};
using value = std::vector<guarded>; // the guards cover every case

struct binding {
  std::string name;
  value v;
};

struct state {
  Formula path;
  std::vector<binding> env;
};

struct context {
  std::vector<std::string> atoms;
  std::vector<guarded> returns;      // (path, result) of each return
  std::vector<Formula> overflows;    // where some operation overflows
  Formula path = f_true();           // the current path, for overflows
  bool in_spec = false;              // pre/post: mathematics, no overflow
  i128 lo = INT_MIN, hi = INT_MAX;   // the range of f's return type

  consteval Lin atom(const std::string &name) {
    std::size_t i = 0;
    while (i < atoms.size() && atoms[i] != name)
      ++i;
    if (i == atoms.size()) {
      if (atoms.size() == max_atoms)
        throw "proof: too many unknowns";
      atoms.push_back(name);
    }
    Lin l;
    l.a[i] = 1;
    return l;
  }
};

consteval m::info strip(m::info e) {
  while (m::is_conversion(e))
    e = m::operands_of(e).front();
  return e;
}

consteval value expr(context &c, const state &s, m::info e);
consteval Formula cond(context &c, const state &s, m::info e, bool negated);

consteval value arith(context &c, const value &x, const value &y,
                      m::operators op) {
  using enum m::operators;
  value r;
  for (const guarded &p : x)
    for (const guarded &q : y) {
      const Formula g = f_and(p.guard, q.guard);
      Lin v;
      if (op == op_plus) v = combine(p.value, q.value, 1);
      else if (op == op_minus) v = combine(p.value, q.value, -1);
      else if (is_const(p.value)) v = scale(q.value, p.value.c);
      else if (is_const(q.value)) v = scale(p.value, q.value.c);
      else if (single_atom(p.value) >= 0 && single_atom(q.value) >= 0) {
        std::string a = c.atoms[single_atom(p.value)];
        std::string b = c.atoms[single_atom(q.value)];
        v = c.atom(a < b ? a + "*" + b : b + "*" + a);
      } else
        throw "proof: a nonlinear product";
      if (!c.in_spec)
        c.overflows.push_back(f_and(
            c.path, f_and(g, f_or(f_atom(combine(v, konst(c.hi + 1), -1)),
                                  f_atom(combine(konst(c.lo - 1), v, -1))))));
      r.push_back({g, v});
    }
  return r;
}

consteval value expr(context &c, const state &s, m::info e) {
  e = strip(e);
  if (m::is_literal(e)) {
    const m::info v = m::constant_of(e);
    const m::info t = m::remove_cv(m::type_of(v));
    if (t == ^^int) return {{f_true(), konst(m::extract<int>(v))}};
    if (t == ^^long) return {{f_true(), konst(m::extract<long>(v))}};
    if (t == ^^long long) return {{f_true(), konst(m::extract<long long>(v))}};
    throw "proof: unsupported literal";
  }
  if (m::is_id_expression(e)) {
    const std::string_view name = m::identifier_of(m::declaration_of(e));
    for (std::size_t i = s.env.size(); i-- > 0;)
      if (s.env[i].name == name)
        return s.env[i].v;
    throw "proof: unknown variable";
  }
  if (m::is_conditional_operator(e)) {
    const Formula yes = cond(c, s, m::condition_of(e), false);
    const Formula no = cond(c, s, m::condition_of(e), true);
    value r;
    for (const guarded &g : expr(c, s, m::true_expression_of(e)))
      r.push_back({f_and(yes, g.guard), g.value});
    for (const guarded &g : expr(c, s, m::false_expression_of(e)))
      r.push_back({f_and(no, g.guard), g.value});
    return r;
  }
  if (m::is_operator_expression(e) && !m::is_function_call(e)) {
    using enum m::operators;
    const m::operators op = m::expression_operator_of(e);
    const auto ops = m::operands_of(e);
    if (ops.size() == 1 && op == op_minus)
      return arith(c, {{f_true(), konst(0)}}, expr(c, s, ops[0]), op_minus);
    if (ops.size() == 2 && (op == op_plus || op == op_minus || op == op_star))
      return arith(c, expr(c, s, ops[0]), expr(c, s, ops[1]), op);
  }
  throw "proof: unsupported expression";
}

// The formula that E is true (or, if NEGATED, false), already negated into
// negation normal form.
consteval Formula cond(context &c, const state &s, m::info e, bool negated) {
  e = strip(e);
  if (m::is_literal(e)) {
    const bool b = m::extract<bool>(m::constant_of(e));
    return b != negated ? f_true() : f_false();
  }
  if (!m::is_operator_expression(e) || m::is_function_call(e))
    throw "proof: unsupported condition";
  using enum m::operators;
  const m::operators op = m::expression_operator_of(e);
  const auto ops = m::operands_of(e);
  if (op == op_exclamation)
    return cond(c, s, ops[0], !negated);
  if (op == op_ampersand_ampersand || op == op_pipe_pipe) {
    const Formula x = cond(c, s, ops[0], negated);
    const Formula y = cond(c, s, ops[1], negated);
    return (op == op_ampersand_ampersand) != negated ? f_and(x, y)
                                                     : f_or(x, y);
  }
  // A comparison x OP y, over every pair of cases of x and y.
  m::operators k = op;
  if (negated) {
    if (op == op_less) k = op_greater_equals;
    else if (op == op_less_equals) k = op_greater;
    else if (op == op_greater) k = op_less_equals;
    else if (op == op_greater_equals) k = op_less;
    else if (op == op_equals_equals) k = op_exclamation_equals;
    else if (op == op_exclamation_equals) k = op_equals_equals;
  }
  Formula r = f_false();
  for (const guarded &p : expr(c, s, ops[0]))
    for (const guarded &q : expr(c, s, ops[1])) {
      const Lin d = combine(q.value, p.value, -1); // y - x
      Formula f;
      if (k == op_less) f = f_atom(combine(d, konst(1), -1));            // y-x-1 >= 0
      else if (k == op_less_equals) f = f_atom(d);                       // y-x >= 0
      else if (k == op_greater) f = f_atom(combine(scale(d, -1), konst(1), -1));
      else if (k == op_greater_equals) f = f_atom(scale(d, -1));
      else if (k == op_equals_equals) f = f_and(f_atom(d), f_atom(scale(d, -1)));
      else if (k == op_exclamation_equals)
        f = f_or(f_atom(combine(d, konst(1), -1)),
                 f_atom(combine(scale(d, -1), konst(1), -1)));
      else
        throw "proof: unsupported operator in a condition";
      r = f_or(r, f_and(f_and(p.guard, q.guard), f));
    }
  return r;
}

// Run statement ST from each state; returns the states that continue after
// it (paths that didn't return).
consteval std::vector<state> exec(context &c, m::info st,
                                  std::vector<state> in) {
  if (st == m::info{} || !m::is_statement(st))
    return in; // an if without else, or its `void` else branch
  if (m::is_compound_statement(st)) {
    for (m::info k : m::statements_of(st))
      in = exec(c, k, std::move(in));
    return in;
  }
  std::vector<state> out;
  for (const state &s : in) {
    c.path = s.path;
    if (m::is_declaration_statement(st)) {
      state t = s;
      for (m::info var : m::declarators_of(st)) {
        if (m::initializer_of(var) == m::info{})
          throw "proof: a declaration needs an initializer";
        t.env.push_back({std::string(m::identifier_of(var)),
                         expr(c, t, m::initializer_of(var))});
      }
      out.push_back(std::move(t));
    } else if (m::is_return_statement(st)) {
      for (const guarded &g : expr(c, s, m::return_operand_of(st)))
        c.returns.push_back({f_and(s.path, g.guard), g.value});
    } else if (m::is_if_statement(st)) {
      state yes = s, no = s;
      yes.path = f_and(s.path, cond(c, s, m::condition_of(st), false));
      no.path = f_and(s.path, cond(c, s, m::condition_of(st), true));
      for (state &t : exec(c, m::then_statement_of(st), {yes}))
        out.push_back(std::move(t));
      for (state &t : exec(c, m::else_statement_of(st), {no}))
        out.push_back(std::move(t));
    } else
      throw "proof: unsupported statement";
  }
  return out;
}

consteval m::info returned(m::info fn) {
  const auto sts = m::statements_of(m::body_of(fn));
  if (sts.size() != 1 || !m::is_return_statement(sts[0]))
    throw "proof: a specification is a single return statement";
  return m::return_operand_of(sts[0]);
}

template <m::info Pre, m::info Post> struct verify {
  consteval bool operator()(m::info fn) const {
    context c;
    const m::info rt = m::remove_cv(m::return_type_of(fn));
    if (rt == ^^long)
      c.lo = LONG_MIN, c.hi = LONG_MAX;
    else if (rt != ^^int)
      throw "proof: f must return int or long";
    state start{f_true(), {}};
    for (m::info p : m::parameters_of(fn)) {
      const std::string name(m::identifier_of(p));
      start.env.push_back({name, {{f_true(), c.atom(name)}}});
    }
    c.in_spec = true;
    const Formula pre = cond(c, start, returned(Pre), false);
    c.in_spec = false;
    // A path that reaches the end without returning must contradict pre.
    const std::vector<state> fall = exec(c, m::body_of(fn), {start});
    for (const state &s : fall)
      if (!unsatisfiable(f_and(pre, s.path)))
        throw "proof: f may reach its end without returning";
    // No operation overflows where pre holds.
    for (const Formula &o : c.overflows)
      if (!unsatisfiable(f_and(pre, o)))
        throw "proof: an operation may overflow";
    // Each result satisfies post.
    c.in_spec = true;
    const std::string result(m::identifier_of(m::parameters_of(Post).back()));
    for (const guarded &r : c.returns) {
      state s = start;
      s.env.push_back({result, {{f_true(), r.value}}});
      const Formula not_post = cond(c, s, returned(Post), true);
      if (!unsatisfiable(f_and(pre, f_and(r.guard, not_post))))
        throw "proof: a result may not satisfy the postcondition";
    }
    return true;
  }
};

} // namespace proof

#endif
