#pragma once

double func_call(double a) { return a * a; }

namespace test_functions {
double func_01(double a) { return a * a; }

double func_02(double a) {
  double b = a * a;
  return b * b;
}

double func_03(double a) {
  a = a * a;
  return a * a;
}

double func_04(double a) { return func_call(a) * a; }

double func_05(double a) {
  double b = func_call(a);
  return b * a;
}

double func_06(double a) {
  double b = a;
  b = func_call(b);
  return b * a;
}

double func_07(double a) {
  double b = 0.0;
  {
    double t = a * a;
    b = t * a;
  }
  return b;
}

} // namespace test_functions
