from in_params import *

""" time testing scripts with 
    - numpy arrays vs sparse matrices
    - storing trajectories vs instantaneous measurement - Joan
    - lambda function loop / def function loop vs large array - DONE = 100x speedup
    - float precision - DONE = complex128 marginally faster, complex64 marginally more converged
"""

# Observables
popf = np.zeros(tgrid.shape, dtype = np.complex128)              # field populations
popq = np.zeros((tgrid.shape[0],2), dtype = np.complex128)       # qubit populations
trac = np.zeros(tgrid.shape, dtype = np.complex128)              # trace
eig = np.zeros((tgrid.shape[0],2), dtype = np.complex128)       # positivity

""" Liouvillians """
d = Iq.shape[0]**2
Lq = G*np.full((N,d,d),(np.kron(sm,sp.T) - 0.5 * (np.kron(sp@sm,Iq) + np.kron(Iq,sp@sm).T)))
Lcas1 = np.full((N,d,d),np.kron(Iq,sp).T)
Lcas2 = np.full((N,d,d),np.kron(sm,Iq))
Lcas3 = np.full((N,d,d),np.kron(sp,Iq))
Lcas4 = np.full((N,d,d),np.kron(Iq,sm).T)
Lcas = lambda b : np.einsum("i, ijk->ijk",b, Lcas1) + np.einsum("i, ijk->ijk",b.conj(),Lcas2) - np.einsum("i, ijk->ijk",b, Lcas3) - np.einsum("i, ijk->ijk", b.conj(), Lcas4)
# Lcas = lambda a : np.array([i*np.kron(Iq,sp).T + i.conj()*np.kron(sm,Iq) - i*np.kron(sp,Iq) - i.conj()*np.kron(Iq,sm).T for i in a])

def init_system(N,qdim, nq):
    a = np.zeros(N, dtype = np.complex128)                           # stochastic variables
    rho = np.zeros((N,qdim*qdim*nqubits), dtype = np.complex128)     # qubit enseble
    rho[:,0] = 1                                                   # |0> initializatoin
    return a, rho

if __name__ == "__main__":

    
    # free evolution
    a, rho = init_system(N, qdim, nqubits)
    print("\nStochastic master eq. without observables")
    t1 = time()
    for tn in range(len(tgrid)):
        a += -0.5*K*a*dt + np.sqrt(K*nth*dt)*(np.random.randn(N)*np.exp(1j*2*np.pi*np.random.randn(N)))
        rho += dt*np.einsum("ijk,ik->ij",Lq+Lcas(a),rho)
    t2 = time()

    t_free_sample = t2-t1
    print(t_free_sample)

    # with observables
    a, rho = init_system(N, qdim, nqubits)
    print("\nSME with observables")
    t3 = time()
    for tn in range(len(tgrid)):
        popf[tn] = np.mean(a.conj()*a)
        popq[tn,0] = rho[:,0].mean(axis = 0)
        popq[tn,1] = rho[:,-1].mean(axis = 0)
        trac[tn] = popq[tn,0] + popq[tn,1]
        a += -0.5*K*a*dt + np.sqrt(K*nth*dt)*(np.random.randn(N)*np.exp(1j*2*np.pi*np.random.randn(N)))
        rho += dt*np.einsum("ijk,ik->ij",Lq+Lcas(a),rho)
    t4 = time()

    t_free_sample = t4-t3
    print(t_free_sample)

    """ plotting """
    fig = plt.figure(tight_layout = True)
    ax1 = fig.add_subplot(2,1,1)
    ax2 = fig.add_subplot(2,1,2)

    ax1.plot(K*tgrid,popf.real,label = "Re")
    ax1.plot(K*tgrid,popf.imag,label = "Im")
    ax1.set_xlabel("$\kappa$t")
    ax1.set_ylabel("<α*(t) α(t)>")
    ax1.legend(loc = 4)
    
    
    ax2.plot(tgrid,trac.real,label = "Tr-Re")
    ax2.plot(tgrid,trac.imag,label = "Tr-Im")
    ax2.plot(tgrid,popq[:,0].real,label = "0-Re")
    ax2.plot(tgrid,popq[:,0].imag,label = "0-Im")
    ax2.plot(tgrid,popq[:,1].real,label = "1-Re")
    ax2.plot(tgrid,popq[:,1].imag,label = "1-Im")
    ax2.set_xlabel("t")
    ax2.set_ylabel("P")
    ax2.legend(loc = 4)

    plt.savefig("test_time_2.png")
    plt.show()
