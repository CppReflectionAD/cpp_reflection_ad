#pragma once

#include <vector>

#include "../ast/ast_walker.hpp"
#include "../generation_context.hpp"

namespace ad {

struct GetDeclarationsWalker : public AstWalker {
  std::vector<DeclarationStatement const *> statements = {};

  int max_nesting = 1;
  int current_nesting = 0;

  constexpr GetDeclarationsWalker() {}

  using AstWalker::walk;

  constexpr void walk(DeclarationStatement *e) override {
    statements.push_back(e);
  }

  constexpr void walk(CompoundStatement *e) override {
    current_nesting += 1;

    if (current_nesting < max_nesting) {
      AstWalker::walk(e);
    }

    current_nesting -= 1;
  }
};
} // namespace ad
