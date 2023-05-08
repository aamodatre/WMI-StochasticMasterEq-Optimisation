import numpy as np

sz = np.diag([(-1)** i for i in range(2)])
sx = np.array([[0,1],[1,0]])
sy = -1j*sz@sx
sm = (sx - 1j* sy)*0.5
sp = (sx + 1j* sy)*0.5

def S(s,i,n = 2):
    """ returns spin matrix acting on ONE qubit in a chain """
    # spins = np.array([sx, sy, sz, sm, sp])
    # s = spins[int(t-1)]
    for _ in range(i,n-1):
        s = np.kron(s,np.identity(2))
    
    if i == 0:
        return s
    
    else:
        for _ in range(0,i):
            s = np.kron(np.identity(2),s)
        return s
    
def A(a,i,d):
    """ temporary - returns direct-product ladder operator for upto 2 modes"""    
    if i == 0:
        return np.kron(a,np.identity(d))
    else:
        return np.kron(np.identity(d),a)

def Da(a,b,ra,rb,d1,d2,n = 2):
    """
    a, b   = operators
    ra, rb = modes acted upon
    d1, d2 = dimensions
    """
    I1 = np.identity(d1*n)    # Qubit system
    I2 = np.identity(d2*d2)    # Field/Cavity
    I = np.identity(len(I1)*len(I2))    # Composite system
    return np.kron(np.kron(I1,A(a,ra,d2)), np.kron(I1,A(b,rb,d2)).T) - 0.5 * (np.kron(np.kron(I1,A(b,rb,d2)@A(a,ra,d2)),I) + np.kron(I,np.kron(I1,A(b,rb,d2)@A(a,ra,d2)).T))

def Dq(a,b,ra,rb,d1,d2,n = 2):
    """ sup. op. on a and b, acting at ra & rb respectively"""

    I1 = np.identity(d1*n)    # Qubit system
    I2 = np.identity(d2*d2)    # Field/Cavity
    I = np.identity(len(I1)*len(I2))    # Composite system
    return np.kron(np.kron(S(a,ra),I2), np.kron(S(b,rb),I2).T) - 0.5 * (np.kron(np.kron(S(b,rb)@S(a,ra),I2),I) + np.kron(I,np.kron(S(b,rb)@S(a,ra),I2).T))

    # if ra == rb == 0:
    #     return np.kron(np.kron(a,I2),np.kron(b,I2).T) - 0.5 * (np.kron(np.kron(b@a, I2),I) + np.kron(I,np.kron(b@a, I2).T))

    # elif ra == rb == 1:
    #     return np.kron(np.kron(I1,a),np.kron(I1,b).T) - 0.5 * (np.kron(np.kron(I1,b@a),I) + np.kron(I,np.kron(I1,b@a).T))

    # elif ra == 0 and rb == 1:
    #     return np.kron(np.kron(I1,a),np.kron(b,I2).T) - 0.5 * (np.kron(np.kron(a,b),I) + np.kron(I,np.kron(a,b).T))

    # elif ra == 1 and rb == 0:
    #     return np.kron(np.kron(a,I2),np.kron(I1,b).T) - 0.5 * (np.kron(np.kron(b,a),I) + np.kron(I,np.kron(b,a).T))