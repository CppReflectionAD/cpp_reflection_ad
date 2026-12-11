#include "../fixtures/functions/st_functions_clang.hpp"
#include "source_transformation/string_compare.hpp"
#include "test_simple_include.hpp"

#include <ad/source_transformation/source_transformation.hpp>

#pragma GCC diagnostic push
#if defined(__clang__)
#pragma GCC diagnostic ignored "-Wc23-extensions"
#endif
char const results[] = {
#embed "../results/source_transformation_primal_clang.hpp"
    , '\0'};
#pragma GCC diagnostic pop

int main(int nargs, char **args) {

  std::string filename = "derivatives.hpp";

  if (nargs >= 2) {
    filename = args[1];
  }

  std::string data = ad::handleNamespacePrimal<^^test_functions>();

  std::ofstream out(filename);
  out << data;
  out.close();

  std::string result_str = results;
  stringCompare(data, result_str);

  TEST_END;
}
