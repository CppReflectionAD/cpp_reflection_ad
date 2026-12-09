#include "../fixtures/functions/st_functions.hpp"
#include "source_transformation/string_compare.hpp"
#include "test_simple_include.hpp"

#include <ad/source_transformation/source_transformation.hpp>

int main() {
  double r1 = ad::eval_primal<^^test_functions::func_02>(2.0);
  EXPECT_EQUAL(r1, 16.0);

  TEST_END;
}
