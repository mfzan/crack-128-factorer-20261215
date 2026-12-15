"""Fast prime factorisation for up to 128 integers below 2^62.

Pipeline per number: one gcd against the primorial of the primes up to
1000 strips every small factor at once, a deterministic Miller-Rabin
test (tiered base sets, exact below 2^64) recognises primes, and
Pollard's rho with Brent's cycle search and batched gcd splits what
is left.  Duplicate inputs are answered from a cache.

I/O: in the grader the single case lives in /input/<id>.in and the
answer goes to /output/<id>.out.  With no such file the program reads
stdin and writes stdout instead, which is how the brief's sample is
checked locally.
"""

import os
import sys
from math import gcd, isqrt

# Primes up to 1000 and their product.  gcd(n, PRIMORIAL_1000) is the
# product of the distinct prime factors of n that are at most 1000.
PRIMES_1000 = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701, 709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919, 929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997)
PRIMORIAL_1000 = 0xbe0f0c31d0243c3e18b15e7eb8fd4a97f3ae4a5a61753efe596658ed204dbc89152cce4f6d45ff31e75e47af0d9ee0769cc2359ed51b3d07670fa3841bfb1ab25c81a32286bc76a00d1099cda6579441ac501c02fc26f0af5f8cc3be08a0bf94463ca1907448cce8674a9e295c0ae0e69e87c82733ac3152cbb92ef1bcbd031323b19855bf71377f659746fb77fab5061f6f26bf8cac3eb81bfac313af73f48414820594f2bbfa1772ed42696

# 1009 is the first prime above 1000, so a leftover with no factor at
# most 1000 and below 1009**2 cannot be composite.
_SMALL_PRIME_LIMIT = 1009 * 1009

# Deterministic Miller-Rabin base sets.  (2, 7, 61) decides every
# n < 4,759,123,141; the first five primes decide n < 2,152,302,898,747;
# the seven bases in the last tuple decide every n < 2^64.
_BASES_SMALL = (2, 7, 61)
_BASES_MID = (2, 3, 5, 7, 11)
_BASES_64 = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def _is_prime(n):
    """Exact primality for n with no prime factor at most 1000, n > 1."""
    if n < _SMALL_PRIME_LIMIT:
        return True
    if n < 4759123141:
        bases = _BASES_SMALL
    elif n < 2152302898747:
        bases = _BASES_MID
    else:
        bases = _BASES_64
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in bases:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho(n):
    """A nontrivial divisor of the odd composite n (Pollard-Brent).

    The polynomial and start are fixed per attempt, so runs are
    deterministic; a failed attempt retries with the next pair.
    """
    for y, c in ((2, 1), (3, 7), (5, 11), (7, 13), (11, 17), (13, 19)):
        g = 1
        r = 1
        q = 1
        x = ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                # Batch 256 differences per gcd: gcd calls dominate
                # the inner loop, and 256 keeps the replay-on-collision
                # cost negligible while halving their number.
                step = 256 if r - k > 256 else r - k
                for _ in range(step):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 256
            r <<= 1
        if g == n:
            # The batch caught both factors at once; replay it slowly.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
    raise ArithmeticError("rho failed")  # unreachable in practice


def _factor(n, out):
    """Append the prime factors of n (with multiplicity) to out."""
    g = gcd(n, PRIMORIAL_1000)
    if g > 1:
        for p in PRIMES_1000:
            if p * p > n:
                break
            while n % p == 0:
                out.append(p)
                n //= p
            if n == 1:
                return
    stack = [n]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        # Perfect powers first: cheaper than Miller-Rabin, and rho
        # is at its slowest exactly on prime squares and cubes.
        r = isqrt(m)
        if r * r == m:
            stack.append(r)
            stack.append(r)
            continue
        c = round(m ** (1.0 / 3.0))
        while c * c * c < m:
            c += 1
        while c * c * c > m:
            c -= 1
        if c > 1 and c * c * c == m:
            stack.extend((c, c, c))
            continue
        if _is_prime(m):
            out.append(m)
            continue
        d = _rho(m)
        stack.append(d)
        stack.append(m // d)


def solve(data):
    """Bytes of one case -> answer text, one line per input number."""
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    nums = nums[1:1 + nums[0]]
    cache = {}
    lines = []
    for n in nums:
        line = cache.get(n)
        if line is None:
            factors = []
            _factor(n, factors)
            factors.sort()
            line = " ".join(map(str, factors))
            cache[n] = line
        lines.append(line)
    return "\n".join(lines) + "\n"


def main():
    try:
        names = [name for name in os.listdir("/input") if name.endswith(".in")]
    except OSError:
        names = []
    if names:
        for name in sorted(names):
            with open(os.path.join("/input", name), "rb") as fh:
                answer = solve(fh.read())
            out_path = os.path.join("/output", name[:-3] + ".out")
            with open(out_path, "w") as fh:
                fh.write(answer)
            os.chmod(out_path, 0o644)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
