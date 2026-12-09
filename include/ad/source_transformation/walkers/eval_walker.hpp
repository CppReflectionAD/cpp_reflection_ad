#pragma once

#include <ranges>
#include <flat_map>

#include "../ast/ast_walker.hpp"
#include "../generation_context.hpp"
#include "../operator_info.hpp"
#include "../string_util.hpp"

namespace ad {
namespace su = ad::string_util;

using Values = std::flat_map<std::string, double>;

struct ExpressionEvalWalker : public AstWalker {
  Values* values;

  double result = 0.0;

  constexpr ExpressionEvalWalker(Values* values) : values(values) {}

  using AstWalker::handle;
  using AstWalker::walk;

  constexpr void walk(OperatorExpression *expr) override {
    std::vector<double> operands = handleOperators(expr->operands);

    OperatorInfo op = getOperatorInfo(expr->op);
    if (operands.size() == 1) {
      throw "handle unary operators";
    } else if (operands.size() == 2) {
      if (op.kind == OperatorKind::Add) {
        result = operands[0] + operands[1];
      } else if (op.kind == OperatorKind::Mul) {
        result = operands[0] * operands[1];
      } else {
        // Assignments
        if (op.kind == OperatorKind::AddAssign) {
          operands[0] += operands[1];

        } else if (op.kind == OperatorKind::Assign) {
          operands[0] = operands[1];
        } else {
          throw "Unhandled operator";
        }

        result = operands[0];
        if (expr->operands[0]->is(ExpressionKind::Id)) {
          (*values)[IdExpression::cast(expr->operands[0])->id] = result;
        } else {
          throw "Unhandled lhs assign";
        }
      }

    } else {
      throw "Unhandled number of operands";
    }
  }

  constexpr void walk(IdExpression *expr) override {
    result = (*values)[expr->id];
  }

  constexpr void walk(LiteralExpression *) override {
    throw "Handle literals";
  }

  constexpr void walk(FunctionCallExpression *) override {
    throw "Handle function calls";
  }

private:
  constexpr std::vector<double>
  handleOperators(std::vector<Expression *> &ops) {
    std::vector<double> operands(ops.size());

    for (size_t i = 0; i < operands.size(); i += 1) {
      ExpressionEvalWalker w = {values};
      w.walk(ops[i]);
      operands[i] = w.result;
    }

    return operands;
  }
};

struct EvalWalker : public AstWalker {
  Values* values;
  double result = 0.0;

  constexpr EvalWalker(Values* values) : values(values) {}

  using AstWalker::walk;

  constexpr void walk(DeclarationStatement *stmt) override {
    ExpressionEvalWalker r = {values};
    r.walk(stmt->initializer);
    (*values)[stmt->var_name] = r.result;
  }

  constexpr void walk(ExpressionStatement *stmt) override {
    ExpressionEvalWalker r = {values};
    r.walk(stmt->expression);
  }

  constexpr void walk(ReturnStatement *stmt) override {
    ExpressionEvalWalker r = {values};
    r.walk(stmt->return_expression);

    result = r.result;
  }
};
} // namespace ad
