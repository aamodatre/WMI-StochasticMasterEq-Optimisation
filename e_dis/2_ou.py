from header import *

""" model Paramters """
K = 1   # Kappa
G = 1   # Gamma
nth = 5 # thermal occupation

""" time parameters """
dt = 0.02
T = 10/K
tgrid = np.linspace(0,int(T), int(T/dt))

""" sampling parameters """
N = int(1e4)

# variable ensemble
a = np.zeros(N, dtype = np.complex128)

# observables - occupation
M = np.zeros(tgrid.shape, dtype = np.complex128)

""" simulation """
for tn, tj in enumerate(tgrid):
    # tn - step index, tj - step value
    M[tn] = np.mean(a.conj()*a)
    a += -0.5*K*a*dt + np.sqrt(K*nth*dt)*np.random.randn(N)


""" plotting """
fig = plt.figure(tight_layout = True)
ax1 = fig.add_subplot(1,1,1)
ax1.plot(K*tgrid,M.real,label = "Re")
ax1.plot(K*tgrid,M.imag,label = "Im")
ax1.set_xlabel("$\kappa$t")
ax1.set_ylabel("<α*(t) α(t)>")
ax1.legend()
plt.savefig("test.png")
plt.show()

