from header import *

""" single qubit stochastic masters eq"""

# qubit parameters
nqubits = 1
qdim = 2

# base qubit operators
Iq = np.identity(qdim)
sp = np.array([[0,1],[0,0]])
sm = np.array([[0,0],[1,0]])

""" model Paramters """
K = 1   # Kappa
G = 0.1   # Gamma
nth = 5 # thermal occupation

""" sampling parameters """
N = int(1e3)

""" Liouvillians """
Lq = G*(np.kron(sm,Iq)@np.kron(Iq,sp).T - 0.5 * (np.kron(sp@sm,Iq) + np.kron(Iq,sp@sm).T))
Lcas = lambda a : np.array([Lq + i*np.kron(Iq,sp).T + i.conj()*np.kron(sm,Iq) - i*np.kron(sp,Iq) - i.conj()*np.kron(Iq,sm).T for i in a])

""" time parameters """
dt = 0.02
T = 10/K
tgrid = np.linspace(0,int(T), int(T/dt))

# observables - occupation
M = np.zeros(tgrid.shape, dtype = np.complex128)    # field poulations
Eig = np.zeros((tgrid.shape[0],2), dtype = np.complex128)
Tr = np.zeros(tgrid.shape, dtype = np.complex128)
RG = np.zeros(tgrid.shape, dtype = np.complex128)
RE = np.zeros(tgrid.shape, dtype = np.complex128)

# Initialization
a = np.zeros(N, dtype = np.complex128)
rho = np.zeros((N,qdim*qdim*nqubits), dtype = np.complex128)
rho[:,-1] = 1

for tn, tj in enumerate(tgrid):
    print(tn)
    # tn - step index, tj - step value
    M[tn] = np.mean(a.conj()*a)
    r = rho.mean(axis = 0).reshape(2,2)
    RE[tn] = r[0,0]
    RG[tn] = r[-1,-1]
    Tr[tn] = np.trace(r)
    Eig[tn,:] = la.eigh(r)[0]
    phi = np.random.randn(N)
    a += -0.5*K*a*dt + np.sqrt(K*nth*dt)*(np.random.randn(N)*np.exp(1j*2*np.pi*phi))
    rho += dt*np.einsum("ijk,ik->ij",Lcas(a),rho)

""" plotting """
fig = plt.figure(tight_layout = True)
ax1 = fig.add_subplot(1,1,1)
ax1.plot(K*tgrid,M.real,label = "Re")
ax1.plot(K*tgrid,M.imag,label = "Im")
ax1.set_xlabel("$\kappa$t")
ax1.set_ylabel("<α*(t) α(t)>")
ax1.legend()
plt.savefig("test1.png")
plt.show()

fig = plt.figure(tight_layout = True)
ax1 = fig.add_subplot(1,1,1)
ax1.plot(tgrid,Tr.real,label = "Re")
ax1.plot(tgrid,Tr.imag,label = "Im")
ax1.set_xlabel("t")
ax1.set_ylabel("Trace")
ax1.legend()
plt.savefig("test2.png")
plt.show()

fig = plt.figure(tight_layout = True)
ax1 = fig.add_subplot(1,1,1)
ax1.plot(tgrid,Eig[:,0].real,label = "0-Re")
ax1.plot(tgrid,Eig[:,0].imag,label = "0-Im")
ax1.plot(tgrid,Eig[:,1].real,label = "1-Re")
ax1.plot(tgrid,Eig[:,1].imag,label = "1-Im")
ax1.set_xlabel("t")
ax1.set_ylabel("Eig")
ax1.legend()
plt.savefig("test3.png")
plt.show()


fig = plt.figure(tight_layout = True)
ax1 = fig.add_subplot(1,1,1)
ax1.plot(tgrid,RE.real,label = "Re")
ax1.plot(tgrid,RE.imag,label = "Im")
ax1.set_xlabel("t")
ax1.set_ylabel("RE")
ax1.legend()
plt.savefig("test4.png")
plt.show()

fig = plt.figure(tight_layout = True)
ax1 = fig.add_subplot(1,1,1)
ax1.plot(tgrid,RG.real,label = "Re")
ax1.plot(tgrid,RG.imag,label = "Im")
ax1.set_xlabel("t")
ax1.set_ylabel("RG")
ax1.legend()
plt.savefig("test5.png")
plt.show()


# Initiate Alpha as zeros

# Loop Structure - at each timestep
# 1. Increment alpha
# 2. Increment rho
# 3. Measure Observables


# tasks
# 2. run dynamics in two different methods