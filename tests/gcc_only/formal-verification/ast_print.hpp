// ast_print.hpp — print a function body as reflection sees it, from a
// [[=std::meta::hooks::function(ast::print)]], so the tree is the one before
// GCC folds.
//
// ast::print returns ast::text, a structural struct holding a pointer to a
// static string (std::define_static_string), which the compiler attaches to
// the function as an annotation. ast::text_of(^^f) finds it again, so the
// program can print the tree when it runs:
//
//   [[=std::meta::hooks::function(ast::print)]] long f(...) { ... }
//   std::puts(ast::text_of(^^f));
//
// The text has two parts: the body printed back as C++ from the tree, and
// the tree itself, one node per line.

#ifndef BODY_HOOK_AST_PRINT_HPP
#define BODY_HOOK_AST_PRINT_HPP

#include <meta>
#include <string>
#include <vector>

namespace ast {

namespace m = std::meta;

namespace detail {

consteval std::string str(std::string_view s) { return std::string(s); }

consteval std::string op_name(m::info e) {
  try {
    return str(m::symbol_of(m::expression_operator_of(e)));
  } catch (...) {
    return "?";
  }
}

consteval std::string literal(m::info e) {
  try {
    return str(m::display_string_of(m::constant_of(e)));
  } catch (...) {
    return "<literal>";
  }
}

consteval m::info strip(m::info e) {
  while (m::is_expression(e) && m::is_conversion(e))
    e = m::operands_of(e).front();
  return e;
}

// For `obj(args...)` through a variable obj (such as std::views::chunk):
// that variable, else a null reflection.
consteval m::info call_object(m::info e) {
  if (!m::is_function_call(e) || !m::is_operator_expression(e) ||
      m::expression_operator_of(e) != m::operators::op_parentheses)
    return {};
  const auto ops = m::operands_of(e);
  if (ops.empty())
    return {};
  const m::info o = strip(ops[0]);
  if (!m::is_id_expression(o))
    return {};
  const m::info d = m::declaration_of(o);
  return m::is_variable(d) ? d : m::info{};
}

// --- the body printed back as C++ --------------------------------------

consteval std::string cxx(m::info e);

consteval std::string cxx_expr(m::info e) {
  e = strip(e);
  if (m::is_literal(e))
    return literal(e);
  if (m::is_id_expression(e))
    return str(m::display_string_of(m::declaration_of(e)));
  if (m::is_conditional_operator(e))
    return "(" + cxx_expr(m::condition_of(e)) + " ? " +
           cxx_expr(m::true_expression_of(e)) + " : " +
           cxx_expr(m::false_expression_of(e)) + ")";
  const auto ops = m::operands_of(e);
  if (const m::info obj = call_object(e); obj != m::info{}) {
    std::string s = str(m::display_string_of(obj)) + "(";
    for (std::size_t i = 1; i < ops.size(); ++i)
      s += (i > 1 ? ", " : "") + cxx_expr(ops[i]);
    return s + ")";
  }
  if (m::is_operator_expression(e)) {
    const std::string op = op_name(e);
    if (ops.size() == 1)
      return op + cxx_expr(ops[0]);
    if (ops.size() == 2)
      return "(" + cxx_expr(ops[0]) + " " + op + " " + cxx_expr(ops[1]) + ")";
  }
  if (m::is_function_call(e)) {
    std::string s = str(m::display_string_of(m::callee_of(e))) + "(";
    for (std::size_t i = 0; i < ops.size(); ++i)
      s += (i ? ", " : "") + cxx_expr(ops[i]);
    return s + ")";
  }
  return "<?>";
}

consteval std::string cxx(m::info st) {
  if (m::is_expression(st))
    return cxx_expr(st);
  if (m::is_compound_statement(st)) {
    std::string s = "{\n";
    for (m::info k : m::statements_of(st))
      s += "  " + cxx(k) + "\n";
    return s + "}";
  }
  if (m::is_return_statement(st))
    return "return " + cxx_expr(m::return_operand_of(st)) + ";";
  if (m::is_expression_statement(st))
    return cxx_expr(m::expression_of(st)) + ";";
  if (m::is_declaration_statement(st)) {
    std::string s;
    for (m::info v : m::declarators_of(st)) {
      s += str(m::display_string_of(m::type_of(v))) + " " +
           str(m::identifier_of(v));
      if (m::initializer_of(v) != m::info{})
        s += " = " + cxx_expr(m::initializer_of(v));
      s += "; ";
    }
    return s;
  }
  return "<statement>";
}

// --- the tree, one node per line -----------------------------------------

consteval std::string node(m::info e) {
  if (m::is_statement(e)) {
    if (m::is_compound_statement(e)) return "compound-statement";
    if (m::is_return_statement(e)) return "return-statement";
    if (m::is_declaration_statement(e)) return "declaration-statement";
    if (m::is_expression_statement(e)) return "expression-statement";
    return "statement";
  }
  if (m::is_literal(e))
    return "literal " + literal(e);
  if (m::is_id_expression(e))
    return "id-expression " + str(m::display_string_of(m::declaration_of(e)));
  if (m::is_conversion(e))
    return "conversion (implicit)";
  if (m::is_conditional_operator(e))
    return "conditional-operator ?:";
  std::string s;
  if (m::is_function_call(e)) {
    if (const m::info obj = call_object(e); obj != m::info{})
      s = "call through " + str(m::display_string_of(obj));
    else
      s = "call";
    if (m::is_operator_expression(e))
      s += ", overloaded operator" + op_name(e);
    std::string callee = str(m::display_string_of(m::callee_of(e)));
    if (const auto w = callee.find(" [with"); w != std::string::npos)
      callee.resize(w); // drop the template arguments
    return s + "\n    -> " + callee;
  }
  if (m::is_operator_expression(e))
    return "operator " + op_name(e);
  return "expression";
}

consteval std::string tree(m::info e, int depth) {
  std::string s(depth * 2, ' ');
  std::string n = node(e);
  // indent the continuation line of a call
  for (std::size_t p = 0; (p = n.find('\n', p)) != std::string::npos; p += 1)
    n.insert(p + 1, std::string(depth * 2, ' '));
  s += n + "\n";
  if (m::is_statement(e)) {
    if (m::is_compound_statement(e))
      for (m::info k : m::statements_of(e)) s += tree(k, depth + 1);
    else if (m::is_return_statement(e))
      s += tree(m::return_operand_of(e), depth + 1);
    else if (m::is_expression_statement(e))
      s += tree(m::expression_of(e), depth + 1);
    else if (m::is_declaration_statement(e))
      for (m::info v : m::declarators_of(e)) {
        s += std::string(depth * 2 + 2, ' ') + "declarator " +
             str(m::identifier_of(v)) + "\n";
        if (m::initializer_of(v) != m::info{})
          s += tree(m::initializer_of(v), depth + 2);
      }
    return s;
  }
  if (m::is_conditional_operator(e)) {
    s += tree(m::condition_of(e), depth + 1);
    s += tree(m::true_expression_of(e), depth + 1);
    s += tree(m::false_expression_of(e), depth + 1);
    return s;
  }
  for (m::info k : m::operands_of(e))
    s += tree(k, depth + 1);
  return s;
}

} // namespace detail

struct text { // structural, so a hook can return it
  const char *str;
};

// The body hook: the body as C++, then the tree.
inline constexpr auto print = [](m::info fn) consteval {
  const m::info body = m::body_of(fn);
  const std::string s = std::string("// ") + m::display_string_of(fn) +
                        ", as the body hook saw it\n" + detail::cxx(body) +
                        "\n\n" + detail::tree(body, 0);
  return text{std::define_static_string(s)};
};

// The text that ast::print attached to FN.
consteval const char *text_of(m::info fn) {
  const auto found = m::annotations_of_with_type(fn, ^^text);
  if (found.size() != 1)
    throw "ast: no [[=std::meta::hooks::function(ast::print)]] on this function";
  return m::extract<text>(found[0]).str;
}

} // namespace ast

#endif
