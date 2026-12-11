#pragma once

#include <string>

#include "../../autograd.h"
#include "../../meta.h"
#include "../throw_helper.hpp"
#include "ast_item.hpp"
#include "expressions.hpp"

namespace ad {

using std::meta::info;
namespace m = ad::meta;

enum class StatementKind {
  Comment,
  Compound,
  Declaration,
  EmptyLine,
  Expression,
  If,
  Return
};

template <StatementKind k> struct StatementKindToClass {
  using type = NoType;
};

template <StatementKind k>
using StatementKindToClass_t = typename StatementKindToClass<k>::type;

struct Statement : public ASTItem {
  StatementKind kind;

  explicit constexpr Statement(StatementKind kind)
      : ASTItem(ASTKind::Statement), kind(kind) {}

  constexpr bool is(StatementKind k) const { return k == kind; }

  constexpr static Statement *cast(ASTItem *item) {
    return static_cast<Statement *>(item);
  }

  template <typename Walker> constexpr void walk(Walker *walker) {
    (void)walker;
  }

  constexpr Statement *clone() override = 0;
};

consteval Statement *statementFromInfo(info s);
consteval std::optional<Statement *> statementFromInfoOrNone(info s);
consteval std::vector<Statement *>
statementFromInfoList(std::vector<info> const &stmts);
constexpr std::vector<Statement *>
cloneStatementVec(std::vector<Statement *> const &vec);
constexpr void freeStatement(Statement *&stmt);

struct CommentStatement : public Statement {
  std::string comment;

  constexpr CommentStatement(std::string const &comment)
      : Statement(StatementKind::Comment), comment(comment) {}

  static constexpr CommentStatement *cast(Statement *stmt) {
    return static_cast<CommentStatement *>(stmt);
  }

  constexpr CommentStatement *clone() override {
    return new CommentStatement(comment);
  }
};
template <> struct StatementKindToClass<StatementKind::Comment> {
  using type = CommentStatement;
};

struct CompoundStatement : public Statement {
  std::vector<Statement *> stmts;

  template <std::ranges::range R>
  constexpr CompoundStatement(R &&stmts)
      : Statement(StatementKind::Compound), stmts(stmts.begin(), stmts.end()) {
    for (Statement *stmt : this->stmts) {
      stmt->parent = this;
    }
  }

  consteval CompoundStatement(info stmt)
      : CompoundStatement(statementFromInfoList(m::statements_of(stmt))) {}

  constexpr ~CompoundStatement() {
    for (Statement *&stmt : stmts) {
      freeStatement(stmt);
    }
  }

  static constexpr CompoundStatement *cast(Statement *stmt) {
    return static_cast<CompoundStatement *>(stmt);
  }

  template <typename Walker> constexpr void walk(Walker *walker) {
    walker->walk(&stmts);
  }

  constexpr CompoundStatement *clone() override {
    return new CompoundStatement(cloneStatementVec(stmts));
  }
};
template <> struct StatementKindToClass<StatementKind::Compound> {
  using type = CompoundStatement;
};

struct DeclarationStatement : public Statement {

  std::string type_name;
  std::string var_name;

  std::optional<Expression *> initializer;

  constexpr DeclarationStatement(std::string_view const &type_name,
                                 std::string_view const &var_name,
                                 std::optional<Expression *> init = {})
      : Statement(StatementKind::Declaration), type_name(type_name),
        var_name(var_name), initializer(init) {
    if (initializer) {
      initializer.value()->parent = this;
    }
  }

  consteval DeclarationStatement(info stmt)
      : DeclarationStatement(
            m::display_string_of(m::type_of(m::declared_variable_of(stmt))),
            m::identifier_of(m::declared_variable_of(stmt)),
            expressionFromInfo(initializer_of(m::declared_variable_of(stmt)))) {
  }

  constexpr ~DeclarationStatement() {
    if (initializer) {
      freeExpression(initializer.value());
    }
  }

  static constexpr DeclarationStatement *cast(Statement *stmt) {
    return static_cast<DeclarationStatement *>(stmt);
  }

  template <typename Walker> constexpr void walk(Walker *walker) {
    if (initializer) {
      walker->walk(initializer.value());
    }
  }

  constexpr DeclarationStatement *clone() override {
    std::optional<Expression *> init = {};
    if (initializer) {
      init = initializer.value()->clone();
    }
    return new DeclarationStatement(type_name, var_name, init);
  }
};
template <> struct StatementKindToClass<StatementKind::Declaration> {
  using type = DeclarationStatement;
};

struct EmptyLineStatement : public Statement {

  constexpr EmptyLineStatement() : Statement(StatementKind::EmptyLine) {}

  static constexpr EmptyLineStatement *cast(Statement *stmt) {
    return static_cast<EmptyLineStatement *>(stmt);
  }

  constexpr EmptyLineStatement *clone() override {
    return new EmptyLineStatement();
  }
};
template <> struct StatementKindToClass<StatementKind::EmptyLine> {
  using type = EmptyLineStatement;
};

struct ExpressionStatement : public Statement {

  Expression *expression;

  constexpr ExpressionStatement(Expression *expr)
      : Statement(StatementKind::Expression), expression(expr) {
    expression->parent = this;
  }

  consteval ExpressionStatement(info stmt)
      : ExpressionStatement(expressionFromInfo(m::expression_of(stmt))) {}

  static constexpr ExpressionStatement *cast(Statement *stmt) {
    return static_cast<ExpressionStatement *>(stmt);
  }

  constexpr ~ExpressionStatement() { freeExpression(expression); }

  template <typename Walker> constexpr void walk(Walker *walker) {
    walker->walk(expression);
  }

  constexpr ExpressionStatement *clone() override {
    return new ExpressionStatement(expression->clone());
  }
};
template <> struct StatementKindToClass<StatementKind::Expression> {
  using type = ExpressionStatement;
};

struct IfStatement : public Statement {
  Expression *condition;
  Statement *true_branch;
  std::optional<Statement *> false_branch;

  constexpr IfStatement(Expression *cond, Statement *true_stmt,
                        std::optional<Statement *> else_stmt = {})
      : Statement(StatementKind::If), condition(cond), true_branch(true_stmt),
        false_branch(else_stmt) {
    condition->parent = this;

    if (!true_branch->is(StatementKind::Compound)) {
      true_branch =
          new CompoundStatement(std::ranges::views::single(true_branch));
    }
    true_branch->parent = this;

    if (false_branch) {
      if (!false_branch.value()->is(StatementKind::Compound) &&
          !false_branch.value()->is(StatementKind::If)) {
        false_branch = new CompoundStatement(
            std::ranges::views::single(false_branch.value()));
      }

      false_branch.value()->parent = this;
    }
  }

#if defined(__clang__)
  consteval IfStatement(info stmt)
      : IfStatement(expressionFromInfo(m::condition_of(stmt)),
                    statementFromInfo(m::then_statement_of(stmt)),
                    statementFromInfoOrNone(m::else_statement_of(stmt))) {}
#endif

  constexpr ~IfStatement() {
    freeExpression(condition);
    freeStatement(true_branch);
    if (false_branch) {
      freeStatement(false_branch.value());
    }
  }

  static constexpr IfStatement *cast(Statement *stmt) {
    return static_cast<IfStatement *>(stmt);
  }

  template <typename Walker> constexpr void walk(Walker *walker) {
    walker->walk(true_branch);
    if (false_branch) {
      walker->walk(false_branch.value());
    }
  }

  constexpr IfStatement *clone() override {
    std::optional<Statement *> false_stmt = {};
    if (false_branch) {
      false_stmt = false_branch.value()->clone();
    }
    return new IfStatement(condition->clone(), true_branch->clone(),
                           false_stmt);
  }
};
template <> struct StatementKindToClass<StatementKind::If> {
  using type = IfStatement;
};

struct ReturnStatement : public Statement {

  Expression *return_expression;

  constexpr ReturnStatement(Expression *expr)
      : Statement(StatementKind::Return), return_expression(expr) {
    return_expression->parent = this;
  }

  consteval ReturnStatement(info stmt)
      : ReturnStatement(expressionFromInfo(m::return_operand_of(stmt))) {}

  static constexpr ReturnStatement *cast(Statement *stmt) {
    return static_cast<ReturnStatement *>(stmt);
  }

  constexpr ~ReturnStatement() { freeExpression(return_expression); }

  template <typename Walker> constexpr void walk(Walker *walker) {
    walker->walk(return_expression);
  }

  constexpr ReturnStatement *clone() override {
    return new ReturnStatement(return_expression->clone());
  }
};
template <> struct StatementKindToClass<StatementKind::Return> {
  using type = ReturnStatement;
};

constexpr std::vector<Statement *>
cloneStatementVec(std::vector<Statement *> const &vec) {
  std::vector<Statement *> r = {};
  r.reserve(vec.size());

  for (Statement *cur : vec) {
    r.push_back(cur->clone());
  }

  return r;
}

constexpr void freeStatement(Statement *&stmt) {
#pragma GCC diagnostic push
#if defined(__clang__)
#pragma GCC diagnostic ignored "-Wdelete-non-abstract-non-virtual-dtor"
#elif defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdelete-non-virtual-dtor"
#endif

  constexpr static auto enumerators =
      std::define_static_array(enumerators_of(^^StatementKind));
  template for (constexpr auto enumerator : enumerators) {
    if (nullptr != stmt && stmt->is([:enumerator:])) {
      delete StatementKindToClass_t<([:enumerator:])>::cast(stmt);
      stmt = nullptr;
      return;
    }
  }

  throw "Unknown expression";

#pragma GCC diagnostic pop
}

consteval Statement *statementFromInfo(info s) {
  if (m::is_compound_statement(s)) {
    return new CompoundStatement(s);
  } else if (m::is_declaration_statement(s)) {
    return new DeclarationStatement(s);
  } else if (m::is_expression_statement(s)) {
    return new ExpressionStatement(s);
#if defined(__clang__)
  } else if (m::is_if_statement(s)) {
    return new IfStatement(s);
#endif
  } else if (m::is_return_statement(s)) {
    return new ReturnStatement(s);
  } else {
    throwKind(s);
    return nullptr;
  }
}

consteval std::optional<Statement *> statementFromInfoOrNone(info s) {
  if (s == info{}) {
    return {};
  }

  return statementFromInfo(s);
}

consteval std::vector<Statement *>
statementFromInfoList(std::vector<info> const &stmts) {
  std::vector<Statement *> r = {};

  for (info stmt : stmts) {
    r.push_back(statementFromInfo(stmt));
  }

  return r;
}

consteval std::vector<Statement *> fromFunctionBody(info body) {
  return statementFromInfoList(m::statements_of(body));
}

constexpr void releaseFunctionBody(std::vector<Statement *> &body) {
  for (Statement *&stmt : body) {
    freeStatement(stmt);
  }
}
} // namespace ad
