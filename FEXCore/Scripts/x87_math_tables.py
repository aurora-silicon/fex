#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Writes FEXCore/Source/Common/X87MathTables.h, the constants for X87Math.h.

All numbers are calculated here with integers of 400 fractional bits, nothing depends on a math library.
"""

P = 400
ONE = 1 << P


def mul(a, b):
    return (a * b) >> P


def div(a, b):
    return (a << P) // b


def atan(num, den):
    # Euler's series: sum of 2^2n * n!^2 / (2n + 1)! * x^(2n + 1) / (1 + x^2)^(n + 1)
    x = div(num, den)
    y = div(mul(x, x), ONE + mul(x, x))
    term = div(x, ONE + mul(x, x))
    total = 0
    n = 0
    while term:
        total += term
        n += 1
        term = mul(term, y) * 2 * n // (2 * n + 1)
    return total


def ln(num, den):
    # 2 * atanh((x - 1) / (x + 1))
    z = div(num - den, num + den)
    zz = mul(z, z)
    total = 0
    n = 1
    while z:
        total += z // n
        z = mul(z, zz) if z > 0 else -mul(-z, zz)
        n += 2
    return 2 * total


def exp(x):
    total = term = ONE
    n = 1
    while term:
        term = mul(term, x) // n
        total += term
        n += 1
    return total


def sin(x):
    total = 0
    term = x
    n = 1
    while abs(term) > 1:
        total += term
        term = -mul(mul(term, x), x) // ((n + 1) * (n + 2))
        n += 2
    return total


PI = 4 * atan(1, 1)
LN2 = ln(2, 1)


def series(coefficients, x):
    total = 0
    for c in reversed(coefficients):
        total = c + mul(total, x)
    return total


def fit(coefficients, low, high, degree):
    """Polynomial through the values of a power series at the Chebyshev nodes of an interval. Nearly the best one of its degree."""
    nodes = []
    for k in range(degree + 1):
        angle = PI * (2 * k + 1) // (2 * (degree + 1))
        c = sin(PI // 2 - angle)
        nodes.append((low + high) // 2 + mul((high - low) // 2, c))
    d = [series(coefficients, x) for x in nodes]
    for j in range(1, degree + 1):
        for i in range(degree, j - 1, -1):
            d[i] = div(d[i] - d[i - 1], nodes[i] - nodes[i - j])
    poly = [d[degree]]
    for i in range(degree - 1, -1, -1):
        shifted = [0] + poly
        for k, c in enumerate(poly):
            shifted[k] -= mul(c, nodes[i])
        shifted[0] += d[i]
        poly = shifted
    return poly


def fixed(value, bits):
    return (value + (1 << (P - bits - 1))) >> (P - bits)


def u128(value, bits):
    v = fixed(value, bits)
    assert 0 <= v < 1 << 128
    return f"U128(0x{v >> 64:016x}ULL, 0x{v & (1 << 64) - 1:016x}ULL)"


def s64(value, bits):
    v = fixed(value, bits)
    assert abs(v) < 1 << 63
    return f"{'-' if v < 0 else ''}0x{abs(v):016x}LL"


def u64(value, bits):
    v = fixed(value, bits)
    assert 0 <= v < 1 << 64
    return f"0x{v:016x}ULL"


out = []


def constants(comment, name, polynomials, values):
    out.append(f"// {comment}")
    out.append("inline constexpr struct {")
    for field, text, kind, _, coefficients in polynomials:
        out.append(f"  // {text}")
        out.append(f"  {kind} {field}[{len(coefficients)}];")
    for field, text, _ in values:
        out.append(f"  // {text}")
        out.append(f"  Uint128 {field};")
    out.append(f"}} {name} = {{")
    for field, _, kind, bits, coefficients in polynomials:
        out.append(f"  .{field} = {{")
        for c in coefficients:
            out.append(f"    {(s64 if kind == 'int64_t' else u64)(c, bits)},")
        out.append("  },")
    for field, _, value in values:
        out.append(f"  .{field} = {value},")
    out.append("};\n")


def alternating(polynomial):
    return [c if n % 2 == 0 else -c for n, c in enumerate(polynomial)]


def table(comment, kind, name, entries, columns=1):
    out.append(f"// {comment}")
    out.append(f"inline constexpr {kind} {name}[{len(entries)}] = {{")
    for i in range(0, len(entries), columns):
        out.append("  " + ", ".join(entries[i:i + columns]) + ",")
    out.append("};\n")


def constant(comment, kind, name, value):
    out.append(f"// {comment}")
    out.append(f"inline constexpr {kind} {name} = {value};\n")


# Logarithm. For each 128th of [1, 2) a factor of 9 bits that takes it close to 1. The first and last ones have to be 1 and 1/2, so that
# the logarithm of the factor cancels out for numbers close to 1.
factors = []
for i in range(128):
    best = min(range(128, 257), key=lambda c: max(abs(c * (128 + i) - (1 << 15)), abs(c * (129 + i) - (1 << 15))))
    if i == 0:
        best = 256
    if i == 127:
        best = 128
    factors.append(best)
    assert max(abs(best * (128 + i) - (1 << 15)), abs(best * (129 + i) - (1 << 15))) <= 1 << 8
    assert abs(best * (128 + i) - (1 << 15)) < 1 << 8
table("Factor for each 128th of [1, 2), in 256ths", "uint16_t", "LogFactor", [str(c) for c in factors], 16)
table("-log2 of the factors, 112 fractional bits", "Uint128", "LogOfFactor", [u128(-div(ln(c, 256), LN2) if c != 256 else 0, 112) for c in factors])
R = ONE >> 7
constants("Logarithm", "LogConstants", [
              ("Poly", "(C0 * r - C1 * r^2 + C2 * r^3 - log2(1 + r)) / r^4 for |r| <= 2^-7, 64 fractional bits", "int64_t", 64,
               fit([(-1) ** n * div(ONE, LN2) // (n + 4) for n in range(60)], -R, R, 7)),
          ], [
              ("C0", "1 / ln(2), 127 fractional bits", u128(div(ONE, LN2), 127)),
              ("C1", "1 / (2 * ln(2)), 128 fractional bits", u128(div(ONE, LN2) // 2, 128)),
              ("C2", "1 / (3 * ln(2)), 128 fractional bits", u128(div(ONE, LN2) // 3, 128)),
          ])

# Power of two
table("2^(i / 64), 126 fractional bits", "Uint128", "ExpOf64th", [u128(exp(LN2 * i // 64), 126) for i in range(65)])
W = LN2 >> 7
fact = [1]
for n in range(1, 80):
    fact.append(fact[-1] * n)
constants("Power of two", "ExpConstants", [
              ("Poly", "(e^w - 1 - w - w^2 / 2 - w^3 / 6) / w^4 for |w| <= ln(2) / 128, 67 fractional bits", "int64_t", 67,
               fit([ONE // fact[n + 4] for n in range(60)], -W, W, 5)),
          ], [
              ("Ln2", "ln(2), 128 fractional bits", u128(LN2, 128)),
              ("C3", "1 / 6, 128 fractional bits", u128(ONE // 6, 128)),
          ])

# Arc tangent
table("atan(i / 64), 127 fractional bits", "Uint128", "AtanOf64th", [u128(atan(i, 64) if i else 0, 127) for i in range(65)])
constant("pi / 2, 126 fractional bits", "Uint128", "HalfPi", u128(PI // 2, 126))
constant("pi, 126 fractional bits", "Uint128", "Pi", u128(PI, 126))
constants("Arc tangent", "AtanConstants", [
              ("Poly", "(atan(t) / t - 1 + t^2 / 3) / t^4 in terms of t^2 <= 2^-14, 64 fractional bits. The signs alternate.", "uint64_t", 64,
               alternating(fit([(-1) ** n * ONE // (2 * n + 5) for n in range(60)], 0, ONE >> 14, 3))),
          ], [
              ("C3", "1 / 3, 128 fractional bits", u128(ONE // 3, 128)),
          ])

# Sine and cosine. The unit of all angles is a quarter of a turn.
table("2 / pi, 256 fractional bits, the highest ones first", "uint64_t", "QuartersPerRadian", [
    f"0x{fixed(div(2 * ONE, PI), 256) >> shift & (1 << 64) - 1:016x}ULL" for shift in (192, 128, 64, 0)
], 4)
# The integers m below 2^64 with the smallest distance of m * a to an integer are denominators of the continued fraction of a. The numbers of
# 64 bits from 2^-21 to 2^63 are such integers with a power of two.
for exponent in range(-21, 63):
    a = div(2 * ONE, PI) << 63 >> 63 - exponent >> 63
    num, den = a, ONE
    h0, h1, k0, k1 = 0, 1, 1, 0
    while True:
        digit = num // den
        h0, h1, k0, k1 = h1, digit * h1 + h0, k1, digit * k1 + k0
        if k1 >= 1 << 64:
            break
        assert h1 == 0 or abs(a * k1 - (h1 << P)) > ONE >> 69
        num, den = den, num - digit * den
Q = PI // 2
power = [ONE]
for n in range(1, 70):
    power.append(mul(power[-1], Q))
table("sin(pi / 2 * i / 64), 127 fractional bits", "Uint128", "SinOf64th", [u128(sin(Q * i // 64) if i < 64 else ONE, 127) for i in range(65)])
constants("Sine and cosine", "SinConstants", [
              ("Sin", "(sin(pi / 2 * h) / h - S1 + S3 * h^2) / h^4 in terms of h^2 <= 2^-14, 67 fractional bits. The signs alternate.", "uint64_t", 67,
               alternating(fit([(-1) ** n * power[2 * n + 5] // fact[2 * n + 5] for n in range(20)], 0, ONE >> 14, 2))),
              ("Cos", "(cos(pi / 2 * h) - 1 + C2 * h^2) / h^4, as above with 65 fractional bits", "uint64_t", 65,
               alternating(fit([(-1) ** n * power[2 * n + 4] // fact[2 * n + 4] for n in range(20)], 0, ONE >> 14, 2))),
          ], [
              ("S1", "pi / 2, 127 fractional bits", u128(Q, 127)),
              ("S3", "(pi / 2)^3 / 6, 128 fractional bits", u128(power[3] // 6, 128)),
              ("C2", "(pi / 2)^2 / 2, 127 fractional bits", u128(power[2] // 2, 127)),
          ])

print("""// SPDX-License-Identifier: MIT
// Written by FEXCore/Scripts/x87_math_tables.py
#pragma once

#include <cstdint>

namespace FEXCore::X87Math {
using Uint128 = unsigned __int128;

constexpr Uint128 U128(uint64_t High, uint64_t Low) {
  return (Uint128 {High} << 64) | Low;
}

// clang-format off
""" + "\n".join(out) + """// clang-format on
} // namespace FEXCore::X87Math""")
