from header import *

# trying the Lcas simulation again - because I have not given up. 

""" setup """

# qubit parameter
nqubits = 2
qdim = 2

# base qubit operators
Iq = np.identity(qdim)
sp = np.array([[0,1],[0,0]])
sm = np.array([[0,0],[1,0]])

# joint qubit operators
IQ  = np.kron(Iq, Iq)               # since only 2 qubits
sp1 = np.kron(sp, Iq)
sp2 = np.kron(Iq, sp)
sm1 = np.kron(sm, Iq)
sm2 = np.kron(Iq, sm)

# field parameters
nfields = 2
fdim = 4                            # modes per field
eps = 0.1                           # pump parameter espilon

# base field operators
If = np.identity(fdim)
a = np.diag([np.sqrt(i) for i in range(1,fdim)],1)
ad = a.T

# joint field operators
IF  = np.kron(If, If)               # since only 2 fields
a1  = np.kron(a,  If)
a1d = np.kron(ad, If)
a2  = np.kron(If, a)
a2d = np.kron(If, ad)

# identity for composite hilbert space
IQF = np.kron(IQ, IF)

""" liouvillians """

# LP (Eq 5)
#   hamiltonian Hp (Eq 5)
Hp = 0.5j*eps*(np.kron(ad, ad) - np.kron(a, a))        # Tensor with IQ later

#   Lp commutator (Eq 4)
Lp = -1j*(np.kron(np.kron(IQ, Hp), IQF) - np.kron(IQF, np.kron(IQ, Hp).T))

#   Lp superoperators (Eq 4)
Lp += np.kron(np.kron(IQ,a1),np.kron(IQ,a1d).T) + np.kron(np.kron(IQ,a2),np.kron(IQ,a2d).T) - 0.5 * (np.kron(IQF, np.kron(IQ,(a1d@a1)).T) + np.kron(np.kron(IQ,(a1d@a1)), IQF) + np.kron(IQF, np.kron(IQ,(a2d@a2)).T) + np.kron(np.kron(IQ,(a2d@a2)), IQF))


# Lq (Eq 1)
# Lq superoperators (Eq 1)
Lq = np.kron(np.kron(sm1,IF),np.kron(sp1,IF).T) + np.kron(np.kron(sm2,IF),np.kron(sp2,IF).T) - 0.5 * (np.kron(np.kron(sp1@sm1, IF), IQF) + np.kron(IQF, np.kron(sp1@sm1, IF).T) + np.kron(np.kron(sp2@sm2, IF), IQF) + np.kron(IQF, np.kron(sp2@sm2, IF).T))

# Lcas (Eq 6) - listing 8 terms explicitly

Lcas1 = np.kron(np.kron(IQ,a1), np.kron(sp1, IF).T)
Lcas2 = np.kron(np.kron(IQ,a2), np.kron(sp2, IF).T)
Lcas3 = np.kron(np.kron(sp1,a1),IQF)
Lcas4 = np.kron(np.kron(sp2,a2),IQF)
Lcas5 = np.kron(np.kron(sm1, IF),np.kron(IQ,a1d).T)
Lcas6 = np.kron(np.kron(sm2, IF),np.kron(IQ,a2d).T)
Lcas7 = np.kron(IQF,np.kron(sm1, a1d).T)
Lcas8 = np.kron(IQF,np.kron(sm2, a2d).T)

Lcas = Lcas1 + Lcas2 - Lcas3 - Lcas4 + Lcas5 + Lcas6 - Lcas7 - Lcas8

# Complete Liouvillian
L = Lp + Lq + Lcas


""" initial conditions  """

# fields in ground state
f0 = np.zeros(fdim**nfields, dtype = np.complex128)
f0[0] = 1

# qubits in ground state
q0 = np.zeros(qdim**nqubits, dtype = np.complex128)
q0[0] = 1
# q0[-1] = 1

# initial state and density matrix
psi_init = np.kron(q0,f0)
rho_init = np.kron(psi_init, psi_init.conj())

""" time evolution """
t_steps = 2*int(1e3)
t_final = 10
t_grid  = np.linspace(0,t_final, t_steps)

sol = solve_ivp(lambda t, y: L.dot(y), (t_grid[0],t_grid[-1]), rho_init, t_eval = t_grid)
rho_t = sol.y
# rho_t = np.zeros(rho_init.shape)

""" obsevables """
trace = IQF.flatten()


O1 = np.kron(np.kron(np.kron(sm,sm),IF), IQF)
O2 = np.kron(np.kron(IQ,np.kron(a,a)), IQF)

O1_mean = trace.dot(O1.dot(rho_t))
O2_mean = trace.dot(O2.dot(rho_t))

""" plotting """
size = 14
fig = plt.figure(figsize = (16,8), tight_layout = True)
ax1 = fig.add_subplot(2,1,1)
ax2 = fig.add_subplot(2,1,2)

ax1.plot(t_grid, np.real(O1_mean), label = "Re")
ax1.plot(t_grid, np.imag(O1_mean), label = "Im")
ax2.plot(t_grid, np.real(O2_mean), label = "Re")
ax2.plot(t_grid, np.imag(O2_mean), label = "Im")
ax1.set_ylabel("$<\sigma_{1}\sigma_{2}>$", fontsize = size)
ax2.set_ylabel("$<a_{1}a_{2}>$", fontsize = size)
ax2.set_xlabel("time", fontsize = size)
ax1.legend()
ax2.legend()
plt.savefig("lcas_obsevables.png")
plt.show()