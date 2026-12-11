// clang_module.cpp — compiled by the clang fork, then linked into the GCC
// program.
//
// Defines Node<kX, float> and Node<kSum, double>. Calls to these from main are
// mangled by GCC and the definitions here by clang, so they link only if the
// two compilers mangle the expression reflections kX and kSum alike.
//
// This file uses only <meta> (all consteval) and arithmetic, so the object
// needs nothing from libc++ at run time and links into a libstdc++ program.

#include "shared.h"

template <class T> T xc::Node<xc::kX, T>::eval(T x, T) { return x; }

template <class T> T xc::Node<xc::kSum, T>::eval(T x, T y) { return x * y + x; }

template struct xc::Node<xc::kX, float>;
template struct xc::Node<xc::kSum, double>;

template <class T> T xc::WorkingNode<0.0, T>::eval(T x, T y) { return x * y; }
template struct xc::WorkingNode<0.0, float>;
