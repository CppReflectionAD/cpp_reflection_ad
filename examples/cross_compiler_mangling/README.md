# Cross-compiler mangling of expression reflections

A program built from objects of **both** reflection forks, where an object
compiled by one has to call a template specialization that the other defined.
The template is keyed by a `std::meta::info` that reflects an *expression*
from a function body, so the linker matches the call to its definition only if
both compilers mangle that reflection to the same name.

| File | Compiler | What it does |
|---|---|---|
| `shared.h` | both | `model(x, y) { return x * y + x; }`, the reflections `kSum` (`x * y + x`) and `kX` (its operand `x`), and the class template `Node<info E, class T>` with a partial specialization for each |
| `gcc_module.cpp` | GCC | defines `Node<kX, double>` |
| `clang_module/clang_module.cpp` | clang | defines `Node<kX, float>` and `Node<kSum, double>` |
| `main.cpp` | GCC | calls all three; links the lot |

`Node<kX, double>` is a GCC-to-GCC call, so it links whatever GCC's mangling
is. `Node<kX, float>` and `Node<kSum, double>` cross from GCC to clang.

## Build

The project is standalone (CMake allows one C++ compiler per project, so it
builds `clang_module/` with `ExternalProject`), and isn't part of the main
build or ctest. With both forks built in `build/`:

```bash
cmake -S examples/cross_compiler_mangling -B build/examples/xc -G Ninja
cmake --build build/examples/xc
./build/examples/xc/xc_main
```

`-DCMAKE_CXX_COMPILER=` and `-DXC_CLANG=` point at other builds of the GCC and
clang forks. `-DXC_COMPOUND=ON` also calls `Node<kSum, double>`.

## What happens today

It doesn't link. The forks' manglings for a reflection template argument have
nothing in common:

- **clang** writes `M`, a kind letter, the operand, then `E`. An expression
  reflection is `Mx <expression> E`
  (`clang-p2996/clang/lib/AST/ItaniumMangle.cpp`, `mangleReflection`).
- **GCC** writes `L Dm`, a two-letter prefix, the operand, then `E`. An
  id-expression is `id <reflection of the entity>`. Any other expression is
  `sorry, unimplemented: mangling a reflection of an expression that is not
  an id-expression` (`gcc-darwin-reflect/gcc/cp/reflect.cc`,
  `reflection_mangle_prefix`).

With the pinned forks (clang `9df123d00d70`, GCC `8eb8a2e9472`), the
default build compiles all three files and fails at the link:

```text
Undefined symbols for architecture arm64:
  "__ZN2xc4NodeILDmidvrZ5modelddE1xEfE4evalEff", referenced from:
      _main in main.cpp.o
```

`nm` on each object shows the two manglings side by side (Mach-O adds a
leading `_`):

| Specialization | GCC (main's reference) | clang (clang module's definition) |
|---|---|---|
| `Node<x, double>` | `_ZN2xc4NodeILDmidvrZ5modelddE1xEdE4evalEdd` (and gcc_module defines it, so this one links) | — |
| `Node<x, float>` | `_ZN2xc4NodeILDmidvrZ5modelddE1xEfE4evalEff` | `_ZN2xc4NodeIMxfL0p_EfE4evalEff` |
| `Node<x * y + x, double>` | `sorry, unimplemented` (with `-DXC_COMPOUND=ON`) | `_ZN2xc4NodeIMxplmlfL0p_fL0p0_fL0p_EdE4evalEdd` |

Reading them:

- GCC's `LDm id vr Z5modelddE1x E` is "an id-expression naming the variable
  `x` local to `model(double, double)`".
- clang's `Mx fL0p_ E` is "an expression: the first parameter of the
  enclosing function", and `Mx pl ml fL0p_ fL0p0_ fL0p_ E` is
  `p0 * p1 + p0`. Neither says which function the parameters belong to, or
  where the expression is, so the same expression in another function with
  the same signature mangles to the same name. clang compares those two
  reflections as unequal, so two different specializations would get one
  symbol, and that breaks the ODR even in a clang-only program.

Making this link needs one mangling for expression reflections that both
forks implement, and that agrees with how each compares them. Two
reflections of equal expressions at different places compare unequal on
clang, while GCC's `compare_reflections` uses `cp_tree_equal`. That
disagreement is why GCC declines to mangle them.
