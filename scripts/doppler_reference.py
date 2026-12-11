"""Generate the free-gas and high-energy capture reference values with mpmath."""

import mpmath as mp

mp.mp.dps = 50
print("mpmath", mp.__version__)
for z in map(mp.mpf, ["0.01", "0.5", "1.5", "5", "100"]):
    ratio = (1 + 1 / (2*z*z))*mp.erf(z) + mp.exp(-z*z)/(mp.sqrt(mp.pi)*z)
    slope = mp.erf(z)/(2*z*z)
    print(float(z), float(ratio), float(slope))

awr, center = mp.mpf("236.006"), mp.mpf("100000")
gn, gg, width = map(mp.mpf, ["0.01", "0.03", "0.02"])
hbar_c = mp.mpf("197.3269804")
k2 = 2 * mp.mpf("939.56542052") * (awr/(awr+1))**2 * center * mp.mpf("1e-6") / hbar_c**2
scale = mp.pi/(100*k2) * gn * gg
gamma = (gn+gg)/2
for offset in map(mp.mpf, ["-0.04", "-0.01", "0", "0.02", "0.06"]):
    def capture(factor):
        delta = width*mp.sqrt(factor)
        z = (offset+1j*gamma)/delta
        w = mp.exp(-z*z)*mp.erfc(-1j*z)
        return scale*mp.sqrt(mp.pi)*mp.re(w)/(gamma*delta)

    print(float(offset), float(capture(1)), float(mp.diff(capture, 1)))

resonance = mp.mpf("6.674")
gn_res, gg = map(mp.mpf, ["0.001493", "0.023"])
k_squared_per_ev = k2 / center
def cold_capture(energy, gf):
    v = mp.sqrt(energy)

    def weighted_capture(w):
        gn = gn_res*w/mp.sqrt(resonance)
        denominator = (resonance-w*w)**2 + (gn+gg+gf)**2/4
        return mp.pi*gn*gg/(100*k_squared_per_ev*denominator)

    slope = mp.mpf("8.617333262e-5")*mp.diff(weighted_capture, v, 2)/(4*awr*energy)
    print(float(energy), float(weighted_capture(v)/energy), float(slope))


for energy in map(mp.mpf, ["0.0253", "1.001151955538169", "6.674", "100", "1000", "9999"]):
    cold_capture(energy, 0)
for energy in map(mp.mpf, ["6.674", "1000", "9900"]):
    cold_capture(energy, mp.mpf("0.02"))
