#pragma once

#include <string>

#include "../../autograd.h"
#include "../../meta.h"
#include "../throw_helper.hpp"
#include "ast_item.hpp"
#include "expressions.hpp"
#include "statements.hpp"

namespace ad {
using std::meta::info;
namespace m = ad::meta;

struct AstWalkerRoot {
  constexpr virtual void walk(Expression *&expr) = 0;
  constexpr virtual void walk(Statement *&stmt) = 0;
  constexpr virtual void walk(std::vector<Statement *> *stmts) = 0;
  constexpr void handle(ASTItem *item) = delete;
};

template <typename Base, typename T> struct NodeHooks : Base {
  using Base::handle;
  using Base::walk;

  constexpr virtual void handle(T *node) { (void)node; }

  constexpr virtual void walk(T *node) {
    handle(node);
    node->walk(this);
  }
};

consteval info composeNodeHooks() {
  info base = ^^AstWalkerRoot;
  for (info e : enumerators_of(^^ExpressionKind)) {
    info node =
        dealias(substitute(^^ExpressionKindToClass_t, {
                                                          constant_of(e)}));
    base = substitute(^^NodeHooks, {
                                       base, node});
  }
  for (info e : enumerators_of(^^StatementKind)) {
    info node =
        dealias(substitute(^^StatementKindToClass_t, {
                                                         constant_of(e)}));
    base = substitute(^^NodeHooks, {
                                       base, node});
  }
  return base;
}

// clang-format 21 splits the splice tokens of a base class into `[ :` and
// `: ]`, which no longer compiles.
// clang-format off
struct AstWalker : [:composeNodeHooks():] {
  // clang-format on

  using Hooks = [:composeNodeHooks():];
  using Hooks::handle;
  using Hooks::walk;

  using StmtVector = std::vector<Statement *>;
  using StmtIter = typename StmtVector::iterator;

  struct StmtStackEntry {
    StmtVector *vec;
    StmtIter *iter;
    bool advance;
  };

  std::vector<StmtStackEntry> stmtInsertStack = {};

  constexpr virtual void walk(Expression * &expr) {
    constexpr static auto enumerators =
        std::define_static_array(enumerators_of(^^ExpressionKind));
    template for (constexpr auto enumerator : enumerators) {
      if (expr->is([:enumerator:])) {
        walk(ExpressionKindToClass_t<([:enumerator:])>::cast(expr));
        return;
      }
    }
    throw "Unknown expression";
  }

  constexpr virtual void walk(Statement * &stmt) {
    constexpr static auto enumerators =
        std::define_static_array(enumerators_of(^^StatementKind));
    template for (constexpr auto enumerator : enumerators) {
      if (stmt->is([:enumerator:])) {
        walk(StatementKindToClass_t<([:enumerator:])>::cast(stmt));
        return;
      }
    }
    throw "Unknown statement";
  }

  constexpr virtual void walk(std::vector<Statement *> * stmts) {
    StmtIter iter = stmts->begin();

    pushInsertStack(stmts, &iter);
    while (iter != stmts->end()) {
      Statement *stmt = *iter;

      walk(stmt);

      if (stmtInsertStack.back().advance) {
        ++iter;
      }
      stmtInsertStack.back().advance = true;
    }
    popInsertStack();
  }

  constexpr void pushInsertStack(StmtVector * vec, StmtIter * iter) {
    stmtInsertStack.push_back({vec, iter, true});
  }

  constexpr void popInsertStack() {
    if (stmtInsertStack.empty()) {
      throw "Can not pop from empty insert stack.";
    }
    stmtInsertStack.pop_back();
  }

  constexpr void removeStatement() {
    if (stmtInsertStack.empty()) {
      throw "No statement body for insertion.";
    }

    StmtStackEntry &b = stmtInsertStack.back();

    StmtIter new_iter = b.vec->erase(*b.iter);

    *b.iter = new_iter;
    b.advance =
        false; // Do not advance, since we already point to the next element.
  }

  constexpr void insertStatement(Statement * stmt) {
    if (stmtInsertStack.empty()) {
      throw "No statement body for insertion.";
    }

    StmtStackEntry &b = stmtInsertStack.back();

    StmtIter new_iter = b.vec->insert(*b.iter, stmt);

    // Advance again to the cur_element
    ++new_iter;
    *b.iter = new_iter;
  }
};

} // namespace ad
