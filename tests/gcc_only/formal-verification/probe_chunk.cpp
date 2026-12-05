// Print the reflected tree of a function that uses std::views::chunk, to see
// what a verifier can recognize. The output is a failing static_assert.

#include <meta>
#include <ranges>
#include <span>
#include <string>
#include <vector>

namespace m = std::meta;

consteval std::string num(long long n) {
  std::string s = n < 0 ? "-" : "";
  unsigned long long u = n < 0 ? -n : n;
  std::string d;
  do d.insert(d.begin(), char('0' + u % 10)); while (u /= 10);
  return s + d;
}

consteval std::string describe(m::info e) {
  std::string s;
  auto add = [&](bool b, const char *n) { if (b) { s += n; s += ' '; } };
  add(m::is_statement(e), "stmt");
  if (m::is_statement(e)) {
    add(m::is_return_statement(e), "return");
    add(m::is_declaration_statement(e), "decl");
    add(m::is_expression_statement(e), "exprstmt");
    return s;
  }
  add(m::is_id_expression(e), "id");
  add(m::is_literal(e), "literal");
  add(m::is_conversion(e), "conversion");
  add(m::is_construct(e), "construct");
  add(m::is_function_call(e), "call");
  add(m::is_operator_expression(e), "op");
  if (m::is_operator_expression(e)) {
    try { s += "op="; s += m::symbol_of(m::expression_operator_of(e)); s += ' '; }
    catch (...) { s += "?? "; }
  }
  if (m::is_function_call(e)) {
    try {
      m::info f = m::callee_of(e);
      s += "callee=";
      s += m::display_string_of(f);
      s += ' ';
    } catch (...) { s += "callee=?? "; }
  }
  if (m::is_id_expression(e)) {
    try { s += "decl="; s += m::display_string_of(m::declaration_of(e)); s += ' '; }
    catch (...) { s += "decl=?? "; }
  }
  try { s += "type="; s += m::display_string_of(m::type_of(e)); }
  catch (...) { s += "type=??"; }
  return s;
}

consteval std::string tree(m::info e, int depth) {
  std::string s(depth * 2, ' ');
  s += describe(e) + "\n";
  if (depth > 14)
    return s;
  if (m::is_statement(e)) {
    if (m::is_compound_statement(e))
      for (m::info c : m::statements_of(e)) s += tree(c, depth + 1);
    else if (m::is_return_statement(e))
      s += tree(m::return_operand_of(e), depth + 1);
    else if (m::is_expression_statement(e))
      s += tree(m::expression_of(e), depth + 1);
    else if (m::is_declaration_statement(e))
      for (m::info v : m::declarators_of(e)) {
        s += std::string(depth * 2 + 2, ' ') + "var " +
             std::string(m::identifier_of(v)) + "\n";
        if (m::initializer_of(v) != m::info{})
          s += tree(m::initializer_of(v), depth + 2);
      }
    return s;
  }
  try {
    for (m::info c : m::operands_of(e)) s += tree(c, depth + 1);
  } catch (...) {
    s += std::string(depth * 2 + 2, ' ') + "(operands_of threw)\n";
  }
  return s;
}

long padding(std::span<const int> v, long k) {
  return std::ranges::distance(v | std::views::chunk(k)) * k - long(v.size());
}

static_assert(false, "\n" + tree(m::body_of(^^padding), 0));
