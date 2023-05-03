from header import *
from mycray import *

class Model(object):

    def __init__(self):
        
        """ amplifier parameters """
        self.nmodes = 2             # n modes
        self.kappa = 1              # k1 = k2
        
        """ field parameters """
        self.d = 4                  # field modes?
        self.e = 0.1                # pump parameter epsilon - thumb rule between 0.1 and 0.5
        self.delta = np.zeros(2)    # detuning
        self.eta = 1

        """ qubit parameters """
        self.nq = 2
        self.gi = np.ones(self.nq)      # longitudinal dephasing
        self.gp = np.zeros(self.nq)     # transverse dephasing

        """ field operators """
        self.a = np.diag([np.sqrt(i) for i in range(1,self.d)],1)

        """ spin operators """
        self.sz = 0.5  * np.array([[1, 0],[0,-1]])
        self.sx = 0.5  * np.array([[0, 1],[1, 0]])
        self.sy = 0.5j * np.array([[0,-1],[1, 0]])
        self.sm = self.sx - 1j* self.sy
        self.sp = self.sx + 1j* self.sy
        self.sop = np.array([self.sm, self.sp])     # Spin operators

        """ temporary definitions for Lcas"""
        self.a1 = np.kron(self.a,np.identity(self.d))
        self.a2 = np.kron(np.identity(self.d),self.a)
        self.a1d = self.a1.T
        self.a2d = self.a2.T

        self.sm1 = np.kron(self.sm, np.identity(2))
        self.sm2 = np.kron(np.identity(2), self.sm)
        self.sp1 = self.sm1.T
        self.sp2 = self.sm2.T

        """ liouvillian """
        self.L = self.Lp() + self.Lp() + self.Lcas()

        """ initial state """
        psi_d = np.zeros(self.d*self.d, dtype = np.complex128)
        psi_d[0] = 1

        one = np.array([0,1])
        zero = np.array([1,0])

        psi_q = np.kron(one, zero)
        psi0 = np.kron(psi_q, psi_d)
        rho_ini = np.kron(psi0, psi0.conj())

        """ time evolution - create separate class/file """
        t_steps = 200
        t_final = 30
        tgrid = np.linspace(0,t_final, t_steps)

        print(rho_ini.shape)
        sol = solve_ivp(lambda t, y: self.L.dot(y), (tgrid[0], tgrid[-1]), rho_ini, t_eval= tgrid)
        rho_t = sol.y


        """ observables - create separate class/file """
        I = np.identity(2*self.nq*self.d*self.d)
        trace = I.flatten()
        Op1 = np.kron(np.kron(np.kron(self.sm, self.sm),np.identity(self.d*self.d)),I)
        Op1_mean = trace.dot(Op1.dot(rho_t))

        fig = plt.figure(figsize= (8,5), tight_layout = True)
        ax = fig.add_subplot(1,1,1)
        ax.plot(tgrid, np.real(Op1_mean))
        ax.plot(tgrid, np.imag(Op1_mean))
        plt.show()



        """ observables """

    
    def Lcas(self):
        Iq = np.identity(self.nq * 2)
        Id = np.identity(self.d * self.d)
        I = np.identity(len(Iq)*len(Id))
        # d = self.d
        # M = np.kron(np.kron(Iq, A(self.a,0,d)), np.kron(S(self.sp,0), Id).T)
        # print(M.shape)
        # 8 terms - can be simplified to 2
        
        c1 = np.kron(np.kron(Iq, self.a1), np.kron(self.sp1, Id).T) # a1.P.sp1
        c2 = np.kron(np.kron(self.sp1, self.a1), I) # sp1.a1.P
        c3 = np.kron(np.kron(self.sm1, Id), np.kron(Iq, self.a1d).T) # sm1.P.a1d
        c4 = np.kron(I, np.kron(self.sm1, self.a1d).T) # P.a1d.sm1
        c5 = np.kron(np.kron(Iq,self.a2), np.kron(self.sp2, Id).T) # a2.P.sp2
        c6 = np.kron(np.kron(self.sp2, self.a2), I) # sp2.a2.P
        c7 = np.kron(np.kron(self.sm2, Id), np.kron(Iq, self.a2d).T) # sm2.P.a2d
        c8 = np.kron(I, np.kron(self.sm2, self.a2d).T) # P.a2d.sm2 

        return c1 - c2 + c3 - c4 + c5 - c6 + c7 - c8

    def Lq(self):
         # !Note possible accidental summation when using sparse matrix functions
        """ D11 + D22 - only longitudinal dephasing """
        return np.sum([Dq(self.sm,self.sp,q,q,2,self.d) for q in range(2)],0)

    def Lp(self):
        Iq = np.identity(2*self.nq)
        Id = np.identity(self.d*self.d)
        I = np.identity(len(Iq)*len(Id))

        H = self.Hp()
        L = -1j*(np.kron(H,I) - np.kron(I,H).T)
        L += Da(self.a, self.a.T, 0,0,2,self.d) + Da(self.a, self.a.T, 1,1,2,self.d)
        # L += np.sum([Da(self.a, self.a.T, i,i,2,self.d) for i in range(2)],0) # !Replace with this after validation
        return L

    def Hp(self):
        Iq = np.identity(2*self.nq)
        return 0.5j*self.e*np.kron(Iq,np.kron(self.a.T,self.a.T))-np.kron(Iq,np.kron(self.a,self.a))

    def time(self):
        pass

def rhodot(t, rho, L):
    return L.dot(rho)


if __name__ == "__main__":
    M = Model()

    # Thursday - 9.30