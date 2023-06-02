from twin_params import *

""" time testing scripts with 
    - numpy arrays vs sparse matrices
    - storing trajectories vs instantaneous measurement - Joan
    - lambda function loop / def function loop vs large array - DONE = 100x speedup
    - float precision - DONE = complex128 marginally faster, complex64 marginally more converged
"""

# Observables
popf = np.zeros(tgrids.shape, dtype = np.complex128)              # field populations
popq = np.zeros((tgridq.shape[0],2), dtype = np.complex128)       # qubit populations
trac = np.zeros(tgridq.shape, dtype = np.complex128)              # trace
eig = np.zeros((tgridq.shape[0],2), dtype = np.complex128)       # positivity

""" Liouvillians """
d = Iq.shape[0]**2
Lq = G*np.full((N,d,d),(np.kron(sm,sp.T) - 0.5 * (np.kron(sp@sm,Iq) + np.kron(Iq,sp@sm).T)))
Lcas1 = np.full((N,d,d),np.kron(Iq,sp).T)
Lcas2 = np.full((N,d,d),np.kron(sm,Iq))
Lcas3 = np.full((N,d,d),np.kron(sp,Iq))
Lcas4 = np.full((N,d,d),np.kron(Iq,sm).T)
Lcas = lambda b : np.einsum("i, ijk->ijk",b, Lcas1) + np.einsum("i, ijk->ijk",b.conj(),Lcas2) - np.einsum("i, ijk->ijk",b, Lcas3) - np.einsum("i, ijk->ijk", b.conj(), Lcas4)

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
    for tn in range(len(tgrids)):
        a += -0.5*K*a*dts + np.sqrt(K*nth*dts)*(np.random.randn(N)*np.exp(1j*2*np.pi*np.random.randn(N)))
        if tn%d_scale == 0:
            rho += dtq*np.einsum("ijk,ik->ij",Lq+Lcas(a),rho)
    t2 = time()

    t_free_sample = t2-t1
    print(t_free_sample)

    # with observables
    a, rho = init_system(N, qdim, nqubits)
    print("\nSME with observables")
    t3 = time()
    for tn in range(len(tgrids)):
        popf[tn] = np.mean(a.conj()*a)
        a += -0.5*K*a*dts + np.sqrt(K*nth*dts)*(np.random.randn(N)*np.exp(1j*2*np.pi*np.random.randn(N)))
        
        if tn%d_scale == 0:
            popq[tn//d_scale,0] = rho[:,0].mean(axis = 0)
            popq[tn//d_scale,1] = rho[:,-1].mean(axis = 0)
            trac[tn//d_scale] = popq[tn//d_scale,0] + popq[tn//d_scale,1]
            rho += dtq*np.einsum("ijk,ik->ij",Lq+Lcas(a),rho)
    t4 = time()

    t_free_sample = t4-t3
    print(t_free_sample)

    """ plotting """
    fig = plt.figure(tight_layout = True)
    ax1 = fig.add_subplot(2,1,1)
    ax2 = fig.add_subplot(2,1,2)

    ax1.plot(K*tgrids,popf.real,label = "Re")
    ax1.plot(K*tgrids,popf.imag,label = "Im")
    ax1.set_xlabel("$\kappa$t")
    ax1.set_ylabel("<α*(t) α(t)>")
    ax1.legend(loc = 4)
    
    
    ax2.plot(tgridq,trac.real,label = "Tr-Re")
    ax2.plot(tgridq,trac.imag,label = "Tr-Im")
    ax2.plot(tgridq,popq[:,0].real,label = "0-Re")
    ax2.plot(tgridq,popq[:,0].imag,label = "0-Im")
    ax2.plot(tgridq,popq[:,1].real,label = "1-Re")
    ax2.plot(tgridq,popq[:,1].imag,label = "1-Im")
    ax2.set_xlabel("t")
    ax2.set_ylabel("P")
    ax2.legend(loc = 4)

    plt.savefig("test_time_4.png")
    plt.show()
