// gcc_module.cpp — compiled by the GCC fork, like main.
//
// Defines Node<kX, double>. main calls it, and since GCC mangles both the
// definition and the call, this pair links whatever GCC's mangling is.

#include "shared.h"

template <class T> T xc::Node<xc::kX, T>::eval(T x, T) { return x; }

template struct xc::Node<xc::kX, double>;

template <class T> T xc::WorkingNode<0.0, T>::eval(T x, T y) { return x * y; }
template struct xc::WorkingNode<0.0, double>;
