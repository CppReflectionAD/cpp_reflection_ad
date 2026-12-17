// main.cpp — compiled by the GCC fork; calls specializations from both
// modules.
//
// Node<kX, double> comes from gcc_module.cpp, Node<kX, float> from
// clang_module.cpp. Configure with -DXC_COMPOUND=ON to call Node<kSum,
// double> from clang_module.cpp too: a compound expression, which GCC can't
// mangle yet.

#include "shared.h"

#include <cstdio>

int main() {
  int failures = 0;
  auto check = [&](const char *what, double got, double want) {
    std::printf("  %-34s %g %s\n", what, got, got == want ? "ok" : "FAIL");
    failures += got != want;
  };

  // GCC module: both sides mangled by GCC.
  check("Node<x, double> (gcc module)", xc::Node<xc::kX, double>::eval(3, 4),
        3);
  // clang module: an id-expression, mangled by each compiler its own way.
  check("Node<x, float> (clang module)", xc::Node<xc::kX, float>::eval(3, 4),
        3);
#ifdef XC_COMPOUND
  // clang module: a compound expression.
  check("Node<x * y + x, double> (clang module)",
        xc::Node<xc::kSum, double>::eval(3, 4), model(3, 4));
#endif

  check("WorkingNode<0.0, double> (gcc module)",
        xc::WorkingNode<0.0, double>::eval(3, 4), 12);
  check("WorkingNode<0.0, float> (clang module)",
        xc::WorkingNode<0.0, float>::eval(3, 4), 12);
  return failures != 0;
}
