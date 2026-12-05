// padding_printer — print padding()'s body as reflection sees it.
//
// [[=std::meta::hooks::function(ast::print)]] makes the compiler call
// ast::print(^^padding) right after it parses padding's body, before GCC
// folds anything. The hook
// renders the body twice, as C++ rebuilt from the tree and as the tree
// itself, into a static string, and the compiler attaches that string to
// padding as an annotation. main finds it with ast::text_of and prints it.
//
// Nothing is computed when the program runs except the printing: the text
// was produced while compiling.
//
// Usage: padding_printer [k]   also calls padding on ten elements in chunks
//                              of k, to show the function itself runs.

#include <cstdio>
#include <cstdlib>
#include <ranges>
#include <span>
#include <vector>

#include "ast_print.hpp"

// How many elements fill up the last chunk of v, in chunks of k.
[[=std::meta::hooks::function(ast::print)]]
long padding(std::span<const int> v, long k) {
  return std::ranges::distance(v | std::views::chunk(k)) * k -
         std::ranges::ssize(v);
}

int main(int argc, char **argv) {
  std::puts(ast::text_of(^^padding));
  if (argc > 1) {
    const long k = std::strtol(argv[1], nullptr, 10);
    if (k < 1) {
      std::fprintf(stderr, "k must be at least 1\n");
      return 1;
    }
    const std::vector<int> data(10, 7);
    std::printf("padding(10 elements, k = %ld) = %ld\n", k, padding(data, k));
  }
}
