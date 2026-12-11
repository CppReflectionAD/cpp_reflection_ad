#pragma once

#include <ranges>
#include <sstream>

#include "../ast/ast_walker.hpp"
#include "../generation_context.hpp"
#include "../operator_info.hpp"
#include "../string_util.hpp"

namespace ad {
namespace su = ad::string_util;

struct ExpressionToCppWalker : public AstWalker {
  std::string code = {};

  using AstWalker::handle;
  using AstWalker::walk;

  constexpr void walk(OperatorExpression *expr) override {
    std::vector<std::string> operands = handleOperators(expr->operands);

    OperatorInfo op = getOperatorInfo(expr->op);
    if (operands.size() == 1) {
      // TODO: Prefix and postfix distinction.
      code += su::joinE(op.symbol, " ", operands[0]);
    } else if (operands.size() == 2) {
      code += su::joinE(operands[0], " ", op.symbol, " ", operands[1]);
    } else {
      throw "Unhandled number of operands";
    }
  }

  constexpr void walk(IdExpression *expr) override { code += expr->id; }

  constexpr void walk(LiteralExpression *expr) override {
    code += expr->literal;
  }

  constexpr void walk(FunctionCallExpression *expr) override {
    std::vector<std::string> operands = handleOperators(expr->operands);

    code += su::joinE(expr->func_name, "(");
    bool first = true;
    for (std::string const &op : operands) {
      if (!first) {
        code += ", ";
      }
      code += op;

      first = false;
    }
    code += ")";
  }

private:
  constexpr std::vector<std::string>
  handleOperators(std::vector<Expression *> &ops) {
    std::vector<std::string> operands(ops.size());

    for (size_t i = 0; i < operands.size(); i += 1) {
      ExpressionToCppWalker w = {};
      w.walk(ops[i]);
      operands[i] = w.code;
    }

    return operands;
  }
};

struct ToCppWalker : public AstWalker {

  std::string code = {};
  GenerationContext *ctx;

  constexpr ToCppWalker(GenerationContext *ctx) : ctx(ctx) {}

  using AstWalker::walk;

  constexpr void walk(CommentStatement *stmt) override {
    code += ctx->format(stmt->comment);
  }

  constexpr void walk(CompoundStatement *stmt) override {
    code += ctx->format("{\n");
    ctx->addIndent();
    AstWalker::walk(stmt);
    ctx->removeIndent();
    code += ctx->format("}\n");
  }

  constexpr void walk(DeclarationStatement *stmt) override {

    std::string s = su::joinE(stmt->type_name, " ", stmt->var_name);
    if (stmt->initializer) {
      ExpressionToCppWalker init_str = {};
      init_str.walk(stmt->initializer.value());
      s = su::joinE(s, " = ", init_str.code);
    }

    code += ctx->format(su::joinE(s, ";\n"));
  }

  constexpr void walk(EmptyLineStatement *stmt) override {
    (void)stmt;
    code += "\n";
  }

  constexpr void walk(ExpressionStatement *stmt) override {
    ExpressionToCppWalker expr_str = {};
    expr_str.walk(stmt->expression);

    code += ctx->format(su::joinE(expr_str.code, ";\n"));
  }

  constexpr void walk(IfStatement *stmt) override {
    ExpressionToCppWalker expr_str = {};
    expr_str.walk(stmt->condition);

    code += ctx->format(su::joinE("if(", expr_str.code, ")"));

    auto addBranch = [this](bool is_compound, Statement *branch) {
      if (is_compound) {
        code += " {\n";
        ctx->addIndent();
        walk(&CompoundStatement::cast(branch)->stmts);
        ctx->removeIndent();
        code += ctx->format("}");
      } else {
        code += "\n";
        ctx->addIndent();
        walk(branch);
        ctx->removeIndent();
      }
    };

    bool true_is_compound = stmt->true_branch->is(StatementKind::Compound);
    addBranch(true_is_compound, stmt->true_branch);

    if (stmt->false_branch) {
      if (true_is_compound) {
        code += " ";
      }
      code += "else";

      bool false_is_compound =
          stmt->false_branch.value()->is(StatementKind::Compound);
      addBranch(false_is_compound, stmt->false_branch.value());

      if (false_is_compound) {
        code += "\n";
      }
    } else {
      if (true_is_compound) {
        code += "\n";
      }
    }
  }

  constexpr void walk(ReturnStatement *stmt) override {
    ExpressionToCppWalker expr_str = {};
    expr_str.walk(stmt->return_expression);

    code += ctx->format(su::joinE("return ", expr_str.code, ";\n"));
  }
};
} // namespace ad
