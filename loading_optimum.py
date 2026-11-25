import numpy as np
from scipy.integrate import solve_ivp
# 1) core cycle, KS >> S, first-order deactivation: ODE vs closed form
kcat, kside, KS, kdec, cat0, S0, t = 5.0, 1.5, 50.0, 0.3, 0.05, 0.1, 6.0
def f(_, y):
    S, P, BP, cat = y
    rP = kcat*cat*S/(KS+S); rB = kside*cat*S/(KS+S)
    return [-(rP+rB), rP, rB, -kdec*cat]
sol = solve_ivp(f, [0, t], [S0, 0, 0, cat0], rtol=1e-10, atol=1e-13)
S, P, BP, cat = sol.y[:, -1]
kc, ks = kcat*cat0/KS, kside*cat0/KS
Lam = (1-np.exp(-kdec*t))/kdec
SM = np.exp(-(kc+ks)*Lam); Pcf = kc/(kc+ks)*(1-SM)
print("ODE P/S0 %.6f  closed form %.6f  (KS>>S approx)" % (P/S0, Pcf))
# 2) second-order deactivation: yield vs loading monotone?
def yld(c0, k2=50.0, k1=0.0, kcat=50.0, kside=10.0, KS=0.5, S0=0.1, t=5.0, dead_side=0.0):
    def g(_, y):
        S, P, BP, cat, dead = y
        sat = S/(KS+S)
        rP = kcat*cat*sat; rB = kside*cat*sat + dead_side*dead*sat
        dc = -k1*cat - k2*cat**2
        return [-(rP+rB), rP, rB, dc, -dc]
    s = solve_ivp(g, [0, t], [S0, 0, 0, c0, 0], rtol=1e-9, atol=1e-12)
    return s.y[1, -1]/S0
loads = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
ys = [yld(c) for c in loads]
print("2nd-order death, yield vs loading:", np.round(ys, 4), "monotone:", np.all(np.diff(ys) > 0))
print("TON (P/cat0):", np.round(np.array(ys)*0.1/loads, 1))
ys2 = [yld(c, dead_side=200.0) for c in loads]
print("dead catalyst promotes side reaction:", np.round(ys2, 4), "argmax loading:", loads[int(np.argmax(ys2))])
# 3) off-cycle dimer free catalyst
KD, ctot = 1e-3, 0.05
c = (-1+np.sqrt(1+8*ctot/KD))*KD/4
print("dimer: exact free %.5f, sqrt approx %.5f, check mass %.6f" % (c, np.sqrt(KD*ctot/2), c+2*c*c/KD))
print("--- scan for an optimum when dead catalyst promotes the side reaction")
best=None
for ds in [50, 200, 1000, 5000]:
    for k2 in [5, 50, 500]:
        for t in [5, 20]:
            ys3 = np.array([yld(c, k2=k2, dead_side=ds, t=t) for c in loads])
            drop = ys3.max() - ys3[-1]
            if best is None or drop > best[0]: best = (drop, ds, k2, t, np.round(ys3, 3))
print("largest drop after the optimum:", best)
print("--- alternatives that should give a true loading optimum")
def yld2(c0, mode, kcat=50.0, KS=0.5, S0=0.1, t=5.0, k1=0.2):
    def g(_, y):
        S, P, BP, cat = y
        sat = S/(KS+S)
        rP = kcat*cat*sat
        if mode == "side_2nd_order_in_cat":   # e.g. a bimetallic side pathway
            rB = 400.0*cat**2*sat; over = 0.0
        else:                                  # catalyst-mediated over-reaction of product
            rB = 0.0; over = 20.0*cat*P
        return [-(rP+rB), rP-over, rB+over, -k1*cat]
    s = solve_ivp(g, [0, t], [S0, 0, 0, c0], rtol=1e-9, atol=1e-12)
    return s.y[1, -1]/S0
for mode in ["side_2nd_order_in_cat", "over_reaction"]:
    ys4 = np.array([yld2(c, mode) for c in loads])
    print(mode, np.round(ys4, 3), "argmax loading", loads[int(np.argmax(ys4))], "drop", round(ys4.max()-ys4[-1], 3))
