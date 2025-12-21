from qutip import (Qobj, about, basis, expect, fock, fock_dm, 
                   mesolve, smesolve, ssesolve, mcsolve, qeye, tensor, 
                   ket2dm, ptrace, isket)
import time
import numpy as np
import matplotlib.pyplot as plt
import itertools
from matplotlib.widgets import Slider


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
	




#Simulation
##Simulate function
def simulate(H, rho0, tlist, e_ops, c_ops=None, sc_ops=None, gamma=0, gamma_m=0, ntraj=1, seed=None, solution_type=None):
    if seed==None:
        seed = int(time.time())

    #Notice: smesolve, ssesolve etc. want c_ops and sc_ops as a list of operators, even when only one is provided
    if not isinstance(sc_ops, list):
        if isinstance(sc_ops, Qobj):
            sc_ops = [sc_ops]
        else:
            raise ValueError("Error: sc_ops must be provided as a Qobj or as a list of Qobj")
        
    if not isinstance(c_ops, list):
        if isinstance(c_ops, Qobj):
            c_ops = [c_ops]
        else:
            raise ValueError("Error: c_ops must be provided as a Qobj or as a list of Qobj")
        
                
    #Mesolve if no probing; ssesolve if probing with no decoherence; smesolve if probing + decoherence
    if solution_type==None or solution_type=="default":
        if gamma_m==0:
            result = mesolve(H,rho0, tlist, e_ops=e_ops, c_ops=c_ops)
        elif gamma==0:
            result = ssesolve(H,rho0,tlist, sc_ops=sc_ops, e_ops=e_ops, ntraj=ntraj, seeds=seed)
        else:
            result = smesolve(H,rho0,tlist, sc_ops=sc_ops, c_ops = c_ops, e_ops=e_ops, ntraj=ntraj, seeds=seed)
	
    if solution_type=="master_eq" or solution_type=="master_equation":
        result = smesolve(H,rho0,tlist, sc_ops=sc_ops, c_ops = c_ops, e_ops=e_ops, ntraj=ntraj, seeds=seed)
	
    if solution_type=="montecarlo" or solution_type=="mcsolve":
        result = mcsolve(H, rho0, tlist, c_ops = sc_ops, e_ops=e_ops, ntraj=ntraj, seeds=seed)
	
	
    return result
	
		
	
##Result dictionary
    #This allows to avoid calling result like: 
    #result.expect[keys["P_fock1"]],but more simply like res["P_fock1"]
def result_dict(result, keys):
    out = {}
    for name, idxs in keys.items():
        if isinstance(idxs, int):
            # single operator → single time series
            out[name] = result.expect[idxs]
        else:
            # list of operators → stack into array (n_ops x n_times)
            out[name] = np.array([result.expect[i] for i in idxs])
    return out



##Extra observables that can be calculated from the primary ones of the result
def secondary_observables(result, tlist, N, L, J, observables):
    N_times = len(tlist)
    out = dict(result)        #superficial copy of the result (doesn't change the original dictionary)

    #Expected positions
    x = []
    for n in range(1,N+1):
        prob_focks = result[f"P_fock{n}"]
        x_n = sum([(i+1)*prob_focks[i] for i in range(L)])
        x.append(x_n)
        out[f"x{n}"] = x_n

    #Spread (standard deviation) of the wavefunction
    for n in range(1,N+1):
        x_sq =  sum([prob_focks[i]*(i+1)**2 for i in range(L)])
        out[f"sigma{n}"] = np.sqrt(np.abs(x_sq-x[n-1]**2))
	
	
    #Expected energies
    ##Calculating energies
    energies = np.zeros(L)
    for k in range(L):
        energies[k] = np.round(-2*J*np.cos(np.pi*(k+1)/(L+1)),6)
        if abs(energies[k])<1e-10:
            energies[k]=0

    for n in range(1,N+1):
        prob_eig = result[f"P_eig{n}"]
        out[f"energy{n}"] = sum([energies[k]*prob_eig[k] for k in range(L)])

	
    #Even and odd subspaces
    for n in range(1,N+1):
        prob_eig = result[f"P_eig{n}"]
        out[f"even{n}"] = sum([prob_eig[l] for l in range(L) if l%2==0])
        out[f"odd{n}"] = sum([prob_eig[l] for l in range(L) if l%2==1])
	
	
    if "two_sites_matrix" in observables and N==2:
        v = result["P_fock_2part"]
        prob_matrix = np.zeros([N_times,L,L])
        for i in range(N_times):
            prob_matrix[i] = v[:, i].reshape([L, L])
        out["two_sites_matrix"] = prob_matrix

    if "two_eigen_matrix" in observables and N==2:
        v = result["P_eigen_twopart"]
        prob_matrix = np.zeros([N_times,L,L])
        for i in range(N_times):
            prob_matrix[i] = v[:, i].reshape([L, L])
        out["two_eigen_matrix"] = prob_matrix


    #Average entropy
    if "entropy_rho1" in observables:
        N_steady = int(N_times/2)
        ent = result["entropy_rho1"]
        ent_steady = ent[N_steady:N_times]
        out["average_entanglement"] = np.mean(ent_steady)
    
    
    return out
	






 
#Plots
def plots(tlist, res, N, L, probed_n=None, draw=None, titles=True, figure_position=False):
    """tlist: time array;
    res: result dictionary;
    N: number of particles;
    L: number of sites;
    draw: list of strings, tells what to draw:
    position: Expected positions of the N particles
    sites_occupations: Probability of occupation of each site for each particle
    eigen_probs: Probability of energy eigenstates for each particle
    probed_site_occ: Expected total occupation of central site
    probed_site_particles: Probability of each particle to be in the probed site
    parity: even and odd space decomposition for each particle	
    """
    N_times = len(tlist)

    def newfig(x=50,y=50,h=700, b=525):    #horizontal and vertical positions, height and base size of the figures
        fig = plt.figure()
        if figure_position==True:
            fig.canvas.manager.window.setGeometry(x, y, h, b)
            #This is useful when plotting with Linux, that otherwise scatters figures
            #around. If False, then the default positioning is used
        return fig
	
    if draw==None:
        draw = ["position", "site_probabilities", "sites_occupations", "eigen_probs", "probed_site_particles", "probed_site_occ",
		 "energy", "parity", "entropy_rho1", "bosonicness", "symmetries", "center_current"]
	
	
    part_colors = ['r','b','g','k', 'm', 'c']
	
    energies = energy_eigs(L)
	
    if "position" in draw or "positions" in draw:
        legend = []
        newfig()
        for n in range(1,N+1):
            plt.plot(tlist, res[f"x{n}"], part_colors[n-1])
            legend.append(f"Particle {n}")
        plt.xlabel(r"$Jt$")
        plt.ylabel(r"$\langle x\rangle(t)$")
        plt.ylim([0.9,L])
        plt.legend(legend)


    #Standard deviation of the position (spread of the wavepacket)
    if "spread" in draw:
        for n in range(1,N+1):
            newfig()
            plt.plot(tlist, res[f"sigma{n}"])
            plt.xlabel(r"$Jt$")
            plt.ylabel(r"$\sigma_x$")
            if titles==True:
                plt.title(f"Standard deviation of the position for particle {n}")
    
	
    if "sites_probabilities" in draw:
        for n in range(1,N+1):
            p_fock = res[f"P_fock{n}"]
            newfig()
            for k in range(L):
                plt.plot(tlist, p_fock[k])
            plt.legend(range(1,L+1))
            plt.xlabel(r"$Jt$")
            plt.ylabel(r"$p_n(t)$")
            if titles==True:
                plt.title(f"Site occupation probabilities for particle {n}")
	
	
    if "sites_occupations" in draw:
        newfig()
        for l in range(L):
            p_occ = res[f"site_occ{l}"]
            plt.plot(tlist, p_occ[0])
        plt.legend(range(1,L+1))
        plt.xlabel(r"$Jt$")
        plt.ylabel(r"$\langle N_{site}\rangle(t)$")
        if titles==True:
            plt.title("Total occupation of each lattice site")
	
	
    if "eigenstates_occupations" in draw:
        newfig()
        for l in range(L):
            p_occ = res[f"eigen_occ{l}"]
            plt.plot(tlist, p_occ[0])
        plt.legend(range(1,L+1))
        plt.xlabel(r"$Jt$")
        plt.ylabel(r"$\langle N_{eig}\rangle(t)$")
        if titles==True:
            plt.title("Total occupation of each energy eigenstate")
	
	
    if "eigen_probs" in draw or "eigenstates_probs" in draw or "prob_eigs" in draw or "P_eig" in draw:
        for n in range(1,N+1):
            p_eig = res[f"P_eig{n}"]
            newfig()
            legend = []
            for k in range(L):
                if k<int(L/2)+1:
                    plt.plot(tlist, p_eig[k])
                else:
                    plt.plot(tlist, p_eig[k], '--')
                legend.append(fr"$|E_{k+1}\rangle$")
            plt.legend(legend)
            plt.xlabel(r"$Jt$")
            plt.ylabel(r"$p_{|E_k\rangle}(t)$")
            #plt.legend(energies)
            if titles==True:
                plt.title(f"Energy eigenstates probabilities for particle {n}")
				
    
	
    if "probed_site_particles" in draw and isinstance(probed_n, int):
        newfig()
        legend = []
        for n in range(1,N+1):
            p_fock = res[f"P_fock{n}"]
            plt.plot(tlist, p_fock[probed_n], part_colors[n-1])
            legend.append(f"Particle {n}")
        plt.xlabel(r"$Jt$")
        plt.ylabel(r"$p_{probed}^{(n)}(t)$")
        plt.legend(legend)
        if titles==True:
            plt.title("Probability of being in the probed site for each particle")
		


    if ("probed_site_occupation" in draw or "probed_site_occ" in draw or "occ_probed" in draw) and isinstance(probed_n, int):
        newfig()
        legend = []
        plt.plot(tlist, res["occ_probed"])
        plt.xlabel(r"Jt")
        plt.ylabel(r"$\langle N_{probed}\rangle$")
        plt.ylim([-0.05,N*1.05])
        if titles==True:
            plt.title("Occupation of the probed site")
    
	
    #Draws occupation number superimposed to parity
    if "occ_probed_parity" in draw or "parity_occ_probed" in draw and isinstance(probed_n, int):
        for n in range(1,N+1):
            fig = newfig()
            ax1 = fig.add_subplot(111)
            line1, = ax1.plot(tlist, res[f"even{n}"], 'r', label="Even subspace")
            line2, = ax1.plot(tlist, res[f"odd{n}"], 'g--', label="Odd subspace")
            ax1.set_xlabel(r"$Jt$")
            ax1.set_ylim([-0.05,1.05])
            ax1.set_ylabel("Subspace probability")

            ax2 = ax1.twinx()
            line3, = ax2.plot(tlist, res["occ_probed"], 'k', lw=0.8, label="Occupation of the probed site")
            ax2.set_ylabel("Occupation")
            ax2.set_ylim([-0.05*N, 1.05*N])

            lines = [line1, line2, line3]
            labels = [l.get_label() for l in lines]
            ax2.legend(lines, labels, loc=[0.47,0.6])
            #ax2.legend(lines, labels, loc="best")

            if titles==True:
                plt.title(f"Parity and occupation of the probed site for particle {n}")
            
	
	
    if "energy" in draw or "energies" in draw:
        for n in range(1,N+1):
            newfig()
            plt.plot(tlist, res[f"energy{n}"])
            plt.xlabel(r"$Jt$")
            plt.ylabel(fr"$\langle E_{n} (t) \rangle $")
            if titles==True:
                plt.title(f"Energy of particle {n}")
		
		
		
    if "parity" in draw:
        for n in range(1,N+1):
            newfig()
            plt.plot(tlist, res[f"even{n}"], 'r')
            plt.plot(tlist, res[f"odd{n}"], 'g--')
            plt.ylim([-0.05,1.05])
            plt.xlabel(r"$Jt$")
            plt.ylabel("Probability")
            plt.legend([f"Even subspace (particle {n})", f"Odd subspace (particle {n})"])
            #plt.legend(["Even subspace (100 trajectories)", "Odd subspace (100 trajectories)"])
	
	
    if "parity_op" in draw:
        for n in range(1,N+1):
            newfig()
            plt.plot(tlist, res[f"Parity_op{n}"])
            plt.xlabel(r"$Jt$")
            plt.ylabel(r"$\langle \Pi\rangle$")
            if titles==True:
                plt.title(f"Parity of particle {n}")
	
    if "entropy_tot" in draw or "entropy" in draw:
        newfig()
        plt.plot(tlist, res["entropy"])
        plt.xlabel(r"$Jt$")
        plt.ylabel(r"$S(t)$")
        if titles==True:
            plt.title(r"Von Neumman entropy of $\rho$")
	
	
    if "entropy_rho1" in draw:
        newfig()
        plt.plot(tlist, res["entropy_rho1"])
        plt.xlabel(r"$Jt$")
        plt.ylabel(r"$S_1(t)$")
        if titles==True:
            plt.title(r"Von Neumman entropy of $\rho_1$")
        if "average_entanglement" in draw:
            plt.text(0.85, 0.15, rf"$L={L}$"+"\n"+r"$k=0.5J$",  transform=plt.gca().transAxes, fontsize=10, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
	
	
    if "bosonicness" in draw and "bosonicness" in res:
        newfig()
        #bosonicness = [0.5*(1+p) for p in res["p_exc"]]
        bosonicness = res["bosonicness"]
        plt.plot(tlist, bosonicness)
        plt.ylim([-0.05,1.05])
        plt.xlabel(r"$Jt$")
        plt.ylabel("Bosonicness")
        if titles==True:
            plt.title(r"Bosonicness: $\frac{1}{2}(1+P_{12})$")
            
	
	
    if N==3 and "symmetries" in draw:
        newfig()
        plt.plot(tlist, res["boson_sub"], 'r')
        plt.plot(tlist, res["fermion_sub"], 'b')
        plt.plot(tlist, res["immanon_sub"], 'g')
        plt.xlabel(r"$Jt$")
        plt.ylabel("Probability")
        plt.legend(["boson", "fermion", "(2,1)-immanon"])
		
	
    if "center_current" in draw:
        newfig()
        plt.plot(tlist, res["ct_current"])
        plt.xlabel(r"$Jt$")
        plt.ylabel(r"$j_c$")
        if titles==True:
            plt.title("Current from the central site")
	
	
    if "center_current_var" in draw:
        newfig()
        plt.plot(tlist, res["ct_current_var"])
        if titles==True:
            plt.title("Variance of the current from the central site")
        plt.xlabel(r"$Jt$")
        plt.ylabel(r"$\langle j_c\rangle^2 - \langle j_c^2\rangle$")
	

    #Site occupation histogram
    if "site_histogram" in draw or "sites_histogram" in draw:
        for n in range(1,N+1):
            prob_focks = np.asarray(res[f"P_fock{n}"])
            prob_focks = prob_focks.real
            fig = newfig()

            ax = occupation_histogram(L, tlist, prob_focks, fig)
            ax.set_xlabel('Site index')
            ax.set_ylabel('Occupation probability')
            if titles==True:
                ax.set_title(f'Particle {n} site probabilities')
            

    
    #Two sites matrix
    if N==2 and "two_sites_matrix" in draw:
        prob_matrix = res["two_sites_matrix"]
        fig = newfig()
        
        ax = two_particles_matrix(L, tlist, prob_matrix, fig)
        ax.set_xlabel('Particle 2 site')
        ax.set_ylabel('Particle 1 site')
        if titles==True:
            ax.set_title('Two-Particle Site Occupation Probability')


    
        
    #Two eigenstates matrix
    if N==2 and "two_eigen_matrix" in draw:
        prob_matrix = res["two_eigen_matrix"]
        fig = newfig()
        ax = two_particles_matrix(L, tlist, prob_matrix, fig)
        ax.set_xlabel('Particle 2 eigenstate')
        ax.set_ylabel('Particle 1 eigenstate')
        if titles==True:
            ax.set_title('Two-Particle Eigenstate Probability')
        
    
    return None






##Builds histogram of occupations
def occupation_histogram(L, tlist, prob, fig):
    N_times = len(tlist)
    x_hist = np.arange(1,L+1)
    bar_width = 0.4

            
    #Create figure and first image
    ax = fig.add_subplot(111)
    plt.subplots_adjust(bottom=0.25)  #slider space

    rects = ax.bar(x_hist, prob[:, 0], color='r', width=bar_width, align='center', label='f')

    #Time text
    time_text = ax.text(1, -0.16, f't = {tlist[0]:.2f}', transform=ax.transAxes,
                    ha='right', va='bottom')

    if L<25:
        ax.set_xticks(x_hist)
            
    ax.set_ylim([0,1.05*np.max(prob)])
        
    # Slider 
    ax_slider = plt.axes([0.2, 0.10, 0.6, 0.03])  # [left, bottom, width, height]
    slider = Slider(ax_slider, 'Time index', 0, N_times-1, valinit=0, valstep=1)

    def update(val):
        n_t = int(slider.val)
        heights = prob[:, n_t]
        for rect, h in zip(rects, heights):
            rect.set_height(h)
        time_text.set_text(f't = {tlist[n_t]:.2f}')
        fig.canvas.draw_idle()

    slider.on_changed(update)

    #Avoids to garbage collect the widgets
    if not hasattr(fig, "_widgets"):
        fig._widgets = []
    fig._widgets.extend([slider] + list(rects))

    return ax



##Builds time-changing matrix of occupation of states for two particles, including eigenstates and site Fock states
def two_particles_matrix(L, tlist, prob_matrix, fig):
        N_times = len(tlist)
        dt = tlist[1]-tlist[0]
		


        #Create figure and first image
        ax = fig.add_subplot(111)
        plt.subplots_adjust(bottom=0.25)  # leave space for slider
        im = ax.imshow(prob_matrix[0], origin='lower', cmap='summer', interpolation='nearest')
        cbar = plt.colorbar(im, ax=ax, label='Probability')
        text_time = ax.text(L+1, -1.5, f't = {tlist[0]:.1f}', ha='right', va='bottom')

        #Modifying the ticks on axis x and y so that they go from 1 to L
        ax.set_xticks(np.arange(L))
        ax.set_xticklabels(np.arange(1, L+1))
        ax.set_yticks(np.arange(L))
        ax.set_yticklabels(np.arange(1, L+1))


        #Probability values text
        texts = []
        for i in range(L):
            for j in range(L):
                txt = ax.text(j, i, f'{prob_matrix[0, i, j]:.3f}', ha='center', va='center', color='black', fontsize=8)
                texts.append(txt)

        #Slider setup
        ax_slider = plt.axes([0.2, 0.1, 0.6, 0.03])  # [left, bottom, width, height]
        slider = Slider(ax_slider, 'Time index', 0, N_times-1, valinit=0, valstep=dt)


        #Slider update function
        def update(val):
            n_t = int(slider.val)
            im.set_data(prob_matrix[n_t])
            text_time.set_text(f't = {tlist[n_t]:.1f}')
            # update the numbers
            idx = 0
            for i in range(L):
                for j in range(L):
                    texts[idx].set_text(f'{prob_matrix[n_t, i, j]:.3f}')
                    idx += 1
            fig.canvas.draw_idle()

        slider.on_changed(update)
		
        if not hasattr(fig, "_widgets"):
            fig._widgets = []
        fig._widgets.extend([slider, im] + texts)

        return ax
