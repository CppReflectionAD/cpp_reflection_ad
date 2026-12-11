void func_01_b(double a, double& a_b, double ret_b) {
  double b_b = 0.0;
  double b = 0.0;
  if(a < 0.0) {
    double t = a * a;
    store(b);
    b = t * a;
    store(t);
  } else {
    double m = a + a;
    store(b);
    b = m * a;
    store(m);
  }

  // return b;
  b_b += ret_b;
  ret_b = 0.0;

  if(a < 0.0) {
    double t_b = 0.0;
    double t;
    restore(t);

    // b = t * a;
    restore(b);
    a_b += t * b_b;
    t_b += a * b_b;
    b_b = 0.0;

    // double t = a * a;
    a_b += a * t_b;
    a_b += a * t_b;
    t_b = 0.0;
  } else {
    double m_b = 0.0;
    double m;
    restore(m);

    // b = m * a;
    restore(b);
    a_b += m * b_b;
    m_b += a * b_b;
    b_b = 0.0;

    // double m = a + a;
    a_b += m_b;
    a_b += m_b;
    m_b = 0.0;
  }

  // double b = 0.0;
  b_b = 0.0;
}

