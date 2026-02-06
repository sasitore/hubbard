from qutip import (Qobj, about, basis, expect, fock, fock_dm, qdiags,
                   mesolve, smesolve, ssesolve, mcsolve, qeye, tensor, 
                   ket2dm, ptrace, isket)
import time
import numpy as np
import matplotlib.pyplot as plt
import itertools



#Dealing with N particles
##Multi-particle tensor: it builds sum of an operator A over all particles
def multipart_tensor(op: Qobj, L: int, N: int, order=1, group_size=None):
	"""op: Qobj, single-particle operator to distribute in the particle slots
	L: int, number of sites
	N: int, number of particles
	order: int, how many times does the operator show up in each tensor product (ex. 2 in a 2-particle potential, 1 in kinetic energy)
	"""
	
	#Notice: Qutip can sum a tensor to 0, without needing redefinitions
	tot = 0
	
	#Applying the operator op order times, and the identity (N-order) times
	I = qeye(L)
	for idx_tuple in itertools.combinations(range(N), order):
		ops = [qeye(L)]*N
		for j in idx_tuple:
			ops[j] = op
		#Adding each new combination to the sum
		tot += tensor(*ops)
	
	return tot




#Eigenstates and eigenvalues
##Non-interacting one-particle eigenstates
def eigenstates0(L):
    eigs = []
    for k in range(1,L+1):
        eig_k = 0
        for n in range(1,L+1):
            eig_k += np.sin(np.pi*k*n/(L+1))*fock(L,n-1)
        eig_k = np.sqrt(2/(L+1))*eig_k  
        eigs.append(eig_k)
    return eigs


def energy_eigs(L, J=1):
	energies = np.zeros(L)
	for k in range(L):
		energies[k] = np.round(-2*J*np.cos(np.pi*(k+1)/(L+1)),6)
		if abs(energies[k])<1e-10:
			energies[k]=0
	return energies

##Minimum and maximum eigenvalues
def minmax_eigvals(t,psi):
    if isket(psi):
        rho = ket2dm(psi)
    else:
        rho=psi
    
    eigvals = rho.eigenenergies()
    
    return [min(eigvals),max(eigvals)]


#Hamiltonian
##Kinetic energy
def kinetic(J, L, N, periodic_boundary=False):
    #Transition operators for the two atoms, +/- 1 position
    tp_ops = [fock(L,i+1)*fock(L,i).dag() for i in range(L-1)]
    if periodic_boundary==True:
        tp_ops += [fock(L,0)*fock(L,L-1).dag()]

    tp = multipart_tensor(sum(tp_ops), L, N)
    tm = tp.dag()
    K = -J*(tp+tm)
    
    return K

##Hamiltonian
def hamiltonian(J, L, N, U0, V_sites, periodic_boundary=False):
    K = kinetic(J, L, N, periodic_boundary)
    
    #On-site 1-particle potential
    V = multipart_tensor(V_sites, L, N)

    #Repulsive 2-particle potential
    U_list = [U0*multipart_tensor(fock_dm(L,i), L, N, order=2) for i in range(L)]
    U = sum(U_list)
    
    H = K+U+V
    
    return H






#Purity and entropies
##Total purity
def purity(t, psi):
    psi = Qobj(psi)
    if isket(psi):
        rho = ket2dm(psi)
    else:
        rho=psi
    return (rho**2).tr()


##Von Neumann entropy of the full rho
def von_neumann_entropy(t, psi):
    if isket(psi):
        rho = ket2dm(psi)
    else:
        rho=psi
        
    eigvals = rho.eigenenergies()  # Eigenvalues of reduced density matrix
    
    # Filter out tiny negative or zero eigenvalues due to numerical noise
    eigvals = np.real_if_close(eigvals)
    eigvals = np.clip(eigvals, 0, 1)  # ensure within [0,1]
    eigvals = eigvals[eigvals > 1e-12]  # remove too-small values to avoid log(0)

    entropy = -np.sum(eigvals * np.log2(eigvals))
    
    return entropy


##Purity of the first particle
def purity_rho1(t, psi):
    if isket(psi):
        rho = ket2dm(psi)
    else:
        rho=psi
    rho1 = rho.ptrace(0)
    return (rho1**2).tr()    


##Von Neumann entropy for the first particle
def von_neumann_entropy_rho1(t, psi):
    if isket(psi):
        rho = ket2dm(psi)
    else:
        rho=psi
    rho1 = rho.ptrace(0)  # Partial trace to obtain the first subsystem

    eigvals = rho1.eigenenergies()  # Eigenvalues of reduced density matrix
    
    # Filter out tiny negative or zero eigenvalues due to numerical noise
    eigvals = np.real_if_close(eigvals)
    eigvals = np.clip(eigvals, 0, 1)  # ensure within [0,1]
    eigvals = eigvals[eigvals > 1e-12]  # remove too-small values to avoid log(0)

    entropy = -np.sum(eigvals * np.log2(eigvals))
    
    return entropy

def von_neumann_entropy_rho2(t, psi):
    if isket(psi):
        rho = ket2dm(psi)
    else:
        rho=psi
    rho1 = rho.ptrace(1)  # Partial trace over the aecond subsystem

    eigvals = rho1.eigenenergies()  # Eigenvalues of reduced density matrix
    
    # Filter out tiny negative or zero eigenvalues due to numerical noise
    eigvals = np.real_if_close(eigvals)
    eigvals = np.clip(eigvals, 0, 1)  # ensure within [0,1]
    eigvals = eigvals[eigvals > 1e-12]  # remove too-small values to avoid log(0)

    entropy = -np.sum(eigvals * np.log2(eigvals))
    
    return entropy





#Useful operators
##Permutation operators on the particle subspaces
def permute_particles(L,*idx):
    #If idx is NOT a series of elements, but a tuple, 
    #a list or a np.array -> Extract it and transform it to a list
    if len(idx) == 1 and isinstance(idx[0], (list, tuple, np.ndarray)):
        idx = list(idx[0])
    else:    
        #If the idx is given as a series of integers, 
        #then the input is a tuple -> Transform to a list
        idx = list(idx)
        
    
    res = 0
    N=len(idx)
    
    #For cycle over all combinations of Fock states
    for comb in itertools.product(range(L),repeat=N):
        comb = np.array(comb)
        comb_swap = comb[[(i-1) for i in idx]]
        vectors = [fock(L,i) for i in comb]
        vectors_swapped = [fock(L,i) for i in comb_swap]
        
        vec0  = tensor(*vectors)
        vec_swap = tensor(*vectors_swapped)
        res += vec0*vec_swap.dag()
        
    return res






##Operator variance (<A^2> - <A>^2)
def var_op(op):
    def f(t, st):
        rho = st if st.isoper else (st*st.dag())  # takes both pure state and density
        m1 = (op*rho).tr()                        # <A>
        m2 = ((op*op)*rho).tr()                   # <A^2>
        return float((m2 - m1*m1).real)
    return f



##Custom potentials
def one_site_V(site, v0, L):
    V = np.zeros(L)
    V[site] = v0
    return Qobj(np.diag(V))

def zero_V(L):
    return Qobj(np.zeros((L,L)))

def linear_V(alpha, L):
    V = alpha*np.arange(L)
    return Qobj(np.diag(V))

def harmonic_central_V(Omega, L):
    V = np.zeros(L)
    ct = int((L-1)/2)
    for i in range(L):
        V[i] = Omega*(ct-i)**2
    return Qobj(np.diag(V))


##Custom measurement and decoherence
###If more sites are given, they are measured together by the same operator, with or without the same gamma
def sites_measurement(sites: int or tuple, gamma, L, N):
    #sites can be a single site (int) or a tuple of sites (many sites probed with the same operator)
    #The following part makes sites a np.array, whether it is a tuple or a scalar
    if np.isscalar(sites):
        sites = np.array([sites])
    else:
        sites = np.array(sites)

    #If gamma is scalar -> same gamma for all probed sites; otherwise, one gamma per each site
    if np.isscalar(gamma):
        gamma = np.full(len(sites), float(gamma))
    else:
        gamma = np.array(gamma, dtype=float)
        if len(gamma) != len(sites):
            raise ValueError(f"gamma and sites must have the same length, "
                f"but given gamma has length {len(gamma)} vs {len(sites)} sites")


    diag = np.zeros(L, dtype=float)
    diag[sites] = np.sqrt(gamma)
    op_1part = qdiags(diag, 0).to('csr')     # sparse diagonal, fastest; csr converts to a faster, more sparse format
    
    return multipart_tensor(op_1part, L, N)


#SITES MEASUREMENT that only checks if there is at least 1 particle in the site(s)
def sites_measurement_nonumber(sites: int or tuple, gamma, L, N):
    #sites can be a single site (int) or a tuple of sites (many sites probed with the same operator)
    #The following part makes sites a np.array, whether it is a tuple or a scalar
    if np.isscalar(sites):
        sites = np.array([sites])
    else:
        sites = np.array(sites)

    #If gamma is scalar -> same gamma for all probed sites; otherwise, one gamma per each site
    if np.isscalar(gamma):
        gamma = np.full(len(sites), float(gamma))
    else:
        gamma = np.array(gamma, dtype=float)
        if len(gamma) != len(sites):
            raise ValueError(f"gamma and sites must have the same length, "
                f"but given gamma has length {len(gamma)} vs {len(sites)} sites")


    diag = np.zeros(L, dtype=float)
    diag[sites] = np.sqrt(gamma)
    op_1part = qdiags(diag, 0).to('csr')     # sparse diagonal, fastest; csr converts to a faster, more sparse format

    sc_ops = multipart_tensor(op_1part, L, N, order=N)
    for n in range(N-1):
        sc_ops = sc_ops - multipart_tensor(op_1part, L, N, order=n)
    
    return sc_ops
    





##Other operators
def parity_op(L, N, n):
    ops = [qeye(L)]*N
    parity = sum([fock(L,i)*fock(L,(L-1)-i).dag() for i in range(L)])
    ops[n-1] = parity
    return tensor(*ops)

def antiparity(L,N):
    parity = sum([1j*(fock(L,ct-i)*fock(L,ct+i).dag() - fock(L,ct+i)*fock(L,ct-i).dag()) for i in range(int(L/2))])
    return multipart_tensor(parity, L, N)




	
