// A deductive proof about a function that uses std::views::chunk, with chunk
// treated as an axiom: the verifier never looks inside the standard library.
//
//   long padding(std::span<const int> v, long k) {
//     return std::ranges::distance(v | std::views::chunk(k)) * k
//            - std::ranges::ssize(v);
//   }
//
// is how many elements fill up the last chunk of v. The body hook proves,
// for every v and k that satisfy padding_pre:
//   1. views::chunk's precondition, k > 0, holds;
//   2. no + - * in padding overflows long;
//   3. padding_post holds: 0 <= r < k.
// If any of them can't be proved, the hook throws a message naming it and
// padding doesn't compile.
//
// How:
// - The hook walks padding's body through reflection. It recognizes the
//   calls by the variables the standard names, not by what the library
//   implements them with: the first operand of `std::views::chunk(k)` is an
//   id-expression whose declaration is ^^std::views::chunk, and likewise for
//   ranges::distance and ranges::ssize. Their bodies are never read.
// - Each value becomes a linear expression over atoms: k, |v| (the size of
//   v), #chunks (the number of chunks), and a product k*#chunks, which is an
//   atom of its own, so everything stays linear.
// - The axiom for views::chunk(k) applied to a range of size n:
//     requires  k >= 1
//     ensures   #chunks >= 0,  k*#chunks >= n,  k*#chunks <= n + k - 1
//   (that is, #chunks = ceil(n / k)). ranges::ssize gives n >= 0.
// - padding_pre and padding_post are read the same way, as conjunctions of
//   linear comparisons.
// - Each obligation is proved by refutation: its negation, together with
//   what is known at that point, has no integer solution, which
//   Fourier–Motzkin elimination with integer tightening shows. An
//   obligation only assumes facts established before it: chunk's
//   precondition is proved without assuming chunk's postcondition.
//
// -DBROKEN=1 drops 1 <= k from the precondition (chunk's precondition fails),
// -DBROKEN=2 claims r < k - 1 (the postcondition fails),
// -DBROKEN=3 drops the bound on the size of v (k*#chunks can overflow).

#include <array>
#include <climits>
#include <cstdio>
#include <meta>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ast_print.hpp"

namespace chunk_proof {

namespace m = std::meta;
using i128 = __int128;
inline constexpr int max_atoms = 12;

// sum(a[i] * atom[i]) + c; as a constraint it means >= 0.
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
consteval Lin scale(Lin x, i128 s) { return combine(konst(0), x, s); }
consteval bool is_const(const Lin &x) {
  for (i128 v : x.a)
    if (v != 0)
      return false;
  return true;
}
// The atom x is exactly 1*atom, or -1.
consteval int single_atom(const Lin &x) {
  int found = -1;
  for (int i = 0; i < max_atoms; ++i)
    if (x.a[i] == 1 && found < 0)
      found = i;
    else if (x.a[i] != 0)
      return -1;
  return x.c == 0 ? found : -1;
}

// --- Fourier–Motzkin over the integers ---------------------------------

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
// Divide by the gcd of the coefficients, rounding the constant down: for
// integers, g*e + c >= 0 is equivalent to e + floor(c/g) >= 0.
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

// Whether the constraints (each >= 0) have no integer solution. Sound: a
// "true" is a proof; a "false" may only mean the method can't show it.
consteval bool infeasible(std::vector<Lin> cs) {
  for (int x = 0; x <= max_atoms; ++x) {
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
      throw "chunk_proof: too many constraints";
    cs = std::move(next);
  }
  return false;
}

// --- reading C++ into linear expressions ------------------------------

struct obligation {
  const char *what;
  Lin goal;        // to prove: goal >= 0
  std::size_t facts; // using only the first `facts` facts
};

struct context {
  std::vector<std::string> atoms;
  std::vector<Lin> facts;
  std::vector<obligation> goals;
  std::vector<std::pair<std::string, Lin>> ints; // integer variables
  std::vector<std::string> ranges;               // range parameters
  bool in_spec = false; // reading pre/post: math, no overflow checks

  consteval Lin atom(const std::string &name) {
    for (std::size_t i = 0; i < atoms.size(); ++i)
      if (atoms[i] == name) {
        Lin l;
        l.a[i] = 1;
        return l;
      }
    if (atoms.size() == max_atoms)
      throw "chunk_proof: too many atoms";
    atoms.push_back(name);
    Lin l;
    l.a[atoms.size() - 1] = 1;
    return l;
  }
  consteval bool is_new(const std::string &name) const {
    for (const auto &a : atoms)
      if (a == name)
        return false;
    return true;
  }
  consteval void require(const char *what, Lin goal) {
    goals.push_back({what, goal, facts.size()});
  }
  consteval void no_overflow(const Lin &v) {
    if (in_spec)
      return;
    require("no overflow of long", combine(konst(LONG_MAX), v, -1));
    require("no overflow of long", combine(v, konst(LONG_MIN), -1));
  }
};

consteval m::info strip(m::info e) {
  while (m::is_conversion(e))
    e = m::operands_of(e).front();
  return e;
}

// The variable that E names, if E is an id-expression.
consteval m::info named(m::info e) {
  e = strip(e);
  return m::is_id_expression(e) ? m::declaration_of(e) : m::info{};
}

// For a call through an object, `obj(args...)`: whether obj is VAR.
consteval bool calls_through(m::info e, m::info var) {
  e = strip(e);
  if (!m::is_function_call(e) || !m::is_operator_expression(e) ||
      m::expression_operator_of(e) != m::operators::op_parentheses)
    return false;
  const auto ops = m::operands_of(e);
  return !ops.empty() && named(ops[0]) == var;
}

consteval std::string range_param(context &c, m::info e) {
  const m::info d = named(e);
  if (d != m::info{})
    for (const auto &r : c.ranges)
      if (r == m::identifier_of(d))
        return r;
  throw "chunk_proof: expected a range parameter";
}

// |v|, the size of range parameter v, with the fact that it is >= 0.
consteval Lin size_of(context &c, const std::string &v) {
  const std::string name = "|" + v + "|";
  const bool fresh = c.is_new(name);
  const Lin n = c.atom(name);
  if (fresh)
    c.facts.push_back(n); // n >= 0
  return n;
}

consteval Lin lin(context &c, m::info e);

consteval std::string product_name(const context &c, int x, int y) {
  if (c.atoms[x] > c.atoms[y])
    std::swap(x, y);
  return c.atoms[x] + "*" + c.atoms[y];
}

// ranges::distance(r): for r a range parameter, |r|; for r = v | chunk(k),
// the number of chunks, by the axiom.
consteval Lin distance_of(context &c, m::info r) {
  r = strip(r);
  if (m::is_function_call(r) && m::is_operator_expression(r) &&
      m::expression_operator_of(r) == m::operators::op_pipe) {
    const auto ops = m::operands_of(r);
    if (!calls_through(ops[1], ^^std::views::chunk))
      throw "chunk_proof: only views::chunk is known on the right of |";
    const std::string v = range_param(c, ops[0]);
    const auto chunk_args = m::operands_of(strip(ops[1]));
    if (chunk_args.size() != 2)
      throw "chunk_proof: views::chunk(k) takes one argument here";
    const Lin k = lin(c, chunk_args[1]);
    const Lin n = size_of(c, v);
    // requires k >= 1
    c.require("precondition of views::chunk: n > 0", combine(k, konst(1), -1));
    const int ka = single_atom(k);
    if (ka < 0)
      throw "chunk_proof: the chunk size must be a variable";
    const std::string name = "#chunks(" + v + "," + c.atoms[ka] + ")";
    const bool fresh = c.is_new(name);
    const Lin cnt = c.atom(name);
    if (fresh) {
      const Lin p = c.atom(product_name(c, ka, single_atom(cnt)));
      c.facts.push_back(cnt);                       // #chunks >= 0
      c.facts.push_back(combine(p, n, -1));         // k*#chunks >= n
      c.facts.push_back(combine(combine(n, k, 1), // k*#chunks <= n + k - 1
                                combine(p, konst(1), 1), -1));
    }
    return cnt;
  }
  return size_of(c, range_param(c, r));
}

consteval Lin lin(context &c, m::info e) {
  e = strip(e);
  if (m::is_literal(e)) {
    const m::info v = m::constant_of(e);
    const m::info t = m::remove_cv(m::type_of(v));
    if (t == ^^int) return konst(m::extract<int>(v));
    if (t == ^^long) return konst(m::extract<long>(v));
    if (t == ^^long long) return konst(m::extract<long long>(v));
    throw "chunk_proof: unsupported literal";
  }
  if (m::is_id_expression(e)) {
    const std::string_view name = m::identifier_of(m::declaration_of(e));
    for (const auto &[n, l] : c.ints)
      if (n == name)
        return l;
    throw "chunk_proof: unknown integer variable";
  }
  if (calls_through(e, ^^std::ranges::distance))
    return distance_of(c, m::operands_of(e)[1]);
  if (calls_through(e, ^^std::ranges::ssize))
    return size_of(c, range_param(c, m::operands_of(e)[1]));
  if (m::is_function_call(e))
    throw "chunk_proof: a call with no axiom";
  if (m::is_operator_expression(e)) {
    using enum m::operators;
    const m::operators op = m::expression_operator_of(e);
    const auto ops = m::operands_of(e);
    if (ops.size() == 1 && op == op_minus) {
      Lin r = scale(lin(c, ops[0]), -1);
      c.no_overflow(r);
      return r;
    }
    if (ops.size() == 2 && (op == op_plus || op == op_minus || op == op_star)) {
      const Lin x = lin(c, ops[0]), y = lin(c, ops[1]);
      Lin r;
      if (op == op_plus)
        r = combine(x, y, 1);
      else if (op == op_minus)
        r = combine(x, y, -1);
      else if (is_const(x))
        r = scale(y, x.c);
      else if (is_const(y))
        r = scale(x, y.c);
      else if (single_atom(x) >= 0 && single_atom(y) >= 0)
        r = c.atom(product_name(c, single_atom(x), single_atom(y)));
      else
        throw "chunk_proof: a nonlinear product";
      c.no_overflow(r);
      return r;
    }
  }
  throw "chunk_proof: unsupported expression";
}

// A condition, as constraints >= 0 that must all hold.
consteval void conjuncts(context &c, m::info e, std::vector<Lin> &out) {
  e = strip(e);
  using enum m::operators;
  if (!m::is_operator_expression(e))
    throw "chunk_proof: a specification is a conjunction of comparisons";
  const m::operators op = m::expression_operator_of(e);
  const auto ops = m::operands_of(e);
  if (op == op_ampersand_ampersand) {
    conjuncts(c, ops[0], out);
    conjuncts(c, ops[1], out);
    return;
  }
  const Lin x = lin(c, ops[0]), y = lin(c, ops[1]);
  if (op == op_less_equals) out.push_back(combine(y, x, -1));
  else if (op == op_less) out.push_back(combine(combine(y, x, -1), konst(1), -1));
  else if (op == op_greater_equals) out.push_back(combine(x, y, -1));
  else if (op == op_greater) out.push_back(combine(combine(x, y, -1), konst(1), -1));
  else if (op == op_equals_equals) {
    out.push_back(combine(x, y, -1));
    out.push_back(combine(y, x, -1));
  } else
    throw "chunk_proof: unsupported comparison";
}

consteval m::info returned(m::info fn) {
  m::info r{};
  for (m::info st : m::statements_of(m::body_of(fn))) {
    if (!m::is_return_statement(st) || r != m::info{})
      throw "chunk_proof: the body must be a single return statement";
    r = m::return_operand_of(st);
  }
  if (r == m::info{})
    throw "chunk_proof: no return statement";
  return r;
}

consteval bool is_integer(m::info t) {
  t = m::remove_cvref(t);
  return t == ^^int || t == ^^long || t == ^^long long;
}

// The hook:
//   [[=std::meta::hooks::function(chunk_proof::verify<^^pre, ^^post>{})]]
// pre takes f's parameters, post those and then the result; both are a
// single return of a conjunction, with the same parameter names as f.
template <m::info Pre, m::info Post> struct verify {
  consteval bool operator()(m::info fn) const {
    context c;
    for (m::info p : m::parameters_of(fn)) {
      const std::string name(m::identifier_of(p));
      if (is_integer(m::type_of(p)))
        c.ints.push_back({name, c.atom(name)});
      else
        c.ranges.push_back(name);
    }
    // What pre says is a fact from the start.
    c.in_spec = true;
    std::vector<Lin> pre;
    conjuncts(c, returned(Pre), pre);
    for (const Lin &l : pre)
      c.facts.push_back(l);
    // The body: its value, with the obligations its operations raise.
    c.in_spec = false;
    const Lin result = lin(c, returned(fn));
    // post, with its last parameter bound to the result.
    c.in_spec = true;
    const auto post_params = m::parameters_of(Post);
    c.ints.push_back({std::string(m::identifier_of(post_params.back())), result});
    std::vector<Lin> post;
    conjuncts(c, returned(Post), post);
    for (const Lin &l : post)
      c.require("postcondition", l);
    // Prove each obligation from the facts established before it.
    for (const obligation &o : c.goals) {
      std::vector<Lin> cs(c.facts.begin(), c.facts.begin() + o.facts);
      cs.push_back(combine(scale(o.goal, -1), konst(1), -1)); // goal <= -1
      if (!infeasible(cs))
        throw o.what;
    }
    return true;
  }
};

} // namespace chunk_proof

// ---------------------------------------------------------------------------

#ifndef BROKEN
#define BROKEN 0
#endif

constexpr bool padding_pre([[maybe_unused]] std::span<const int> v, long k) {
#if BROKEN == 1
  return k <= 1048576 && std::ranges::ssize(v) <= 1099511627776;
#elif BROKEN == 3
  return 1 <= k && k <= 1048576;
#else
  return 1 <= k && k <= 1048576 && std::ranges::ssize(v) <= 1099511627776;
#endif
}

constexpr bool padding_post([[maybe_unused]] std::span<const int> v, long k,
                            long r) {
#if BROKEN == 2
  return 0 <= r && r < k - 1;
#else
  return 0 <= r && r < k;
#endif
}

// How many elements fill up the last chunk of v, in chunks of k.
// Two hooks: the proof, and ast::print, which keeps the tree it saw.
[[=std::meta::hooks::function(chunk_proof::verify<^^padding_pre, ^^padding_post>{}),
  =std::meta::hooks::function(ast::print)]]
long padding(std::span<const int> v, long k) {
  return std::ranges::distance(v | std::views::chunk(k)) * k -
         std::ranges::ssize(v);
}

int main() {
  std::puts(ast::text_of(^^padding));
  const std::vector<int> data(10, 7);
  for (long k : {1L, 3L, 4L, 5L, 10L, 16L}) {
    const long r = padding(data, k);
    std::printf("padding(10 elements, k = %2ld) = %2ld   post holds: %s\n", k,
                r, padding_post(data, k, r) ? "yes" : "no");
  }
}
