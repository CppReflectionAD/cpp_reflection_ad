std::pair<double, double> func_01_d(double a, double a_d) {
  double b_d = 0.0;
  double b = 0.0;
  if(a < 0.0) {
    double t_d = a * a_d + a * a_d;
    double t = a * a;
    b_d = a * t_d + t * a_d;
    b = t * a;
  } else {
    double m_d = a_d + a_d;
    double m = a + a;
    b_d = a * m_d + m * a_d;
    b = m * a;
  }
  return std::make_pair(b, b_d);
}

