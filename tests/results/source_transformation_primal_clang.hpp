double func_01(double a) {
  double b = 0.0;
  if(a < 0.0) {
    double t = a * a;
    b = t * a;
  } else {
    double m = a + a;
    b = m * a;
  }
  return b;
}

