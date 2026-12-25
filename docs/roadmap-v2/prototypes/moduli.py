"""How many residue channels does each kind of multiply-add unit need?"""
from math import gcd, inf, isqrt, log2

K = 2048
# The library's rule: 2 P + log2(K) + about 2 bits must fit into the product of the moduli
FORMATS = {"FP64": 56, "80-bit": 68, "FP128": 120, "256-bit": 240, "512-bit": 512}
NEED = {name: 2 * P + log2(K) + 2 for name, P in FORMATS.items()}
fp64_limit = 2 * isqrt((2**53 - 1) // K)  # residues of at most m / 2 in size, K products below 2^53
UNITS = {
    "INT8 dot product: moduli up to 256": 256,
    "integer multiply-add, 128 products per sum: up to 8191": 8191,
    "integer multiply-add, 512 products per sum: up to 4095": 4095,
    "FP32 multiply-add, 64 products per sum: up to 1023": 1023,
    f"FP64 multiply-add, {K} products per sum: up to {fp64_limit}": fp64_limit,
}


def choose(limit, need, allowed=lambda m: True, start=()):
    """The largest coprime moduli up to the limit, until their product has enough bits, and these bits"""
    moduli, bits, m = list(start), sum(map(log2, start)), limit
    while bits < need and m > 1:
        if allowed(m) and all(gcd(m, x) == 1 for x in moduli):
            moduli.append(m)
            bits += log2(m)
        m -= 1
    return moduli, bits


def has_root_of_minus_one(m):
    """For these moduli, a complex product takes only two real ones: all prime factors are 1 mod 4"""
    p = 2
    while m > 1:
        if m % p == 0:
            if p % 4 != 1:
                return False
            m //= p
        else:
            p += 1
    return True


print(f"Channels at K = {K}:", ", ".join(FORMATS))
for name, limit in UNITS.items():
    counts = []
    for need in NEED.values():
        moduli, bits = choose(limit, need)
        counts.append(str(len(moduli)) if bits >= need else "impossible")
    print(f"  {name}:", ", ".join(counts))
moduli, bits = choose(256, inf)
print(f"  Moduli up to 256 end at {len(moduli)} channels with {bits:.0f} bits, which is P = {(bits - 2 - log2(K)) / 2:.0f}.")

print("\nReal INT8 products for one complex product: as four real products, as three (3M), and the best mix with 2M")
good, _ = choose(256, inf, has_root_of_minus_one)
for name in ("FP64", "FP128"):
    plain = len(choose(256, NEED[name])[0])
    mixes = []
    for two in range(len(good) + 1):
        moduli, bits = choose(256, NEED[name], start=good[:two])
        if bits >= NEED[name]:
            mixes.append((2 * two + 3 * (len(moduli) - two), two))
    cost, two = min(mixes)
    print(f"  {name}: {4 * plain}, {3 * plain}, {cost} ({two} moduli with two products, the others with three)")
