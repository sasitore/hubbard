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
    if "entropy_rho1" in observables or "average_entanglement" in observables:
        N_steady = int(N_times/5)
        ent = result["entropy_rho1"]
        ent_steady = ent[N_steady:N_times]
        out["average_entanglement"] = np.mean(ent_steady)
    
    
    return out
	






 
#Plots
def plots(tlist, res, N, L, J, probed_n=None, draw=None, titles=True, figure_position=False, font_sizes=None):
    """tlist: time array;
    res: result dictionary;
    N: number of particles;
    L: number of sites;
    draw: list of strings, tells what figures to draw
    title: shows figure titles if True
    figure_position: if True, puts the figures in a certain part of the screen (useful when using Linux, that spreads figures around)
    font_sizes: specifies font sizes; if None, default
    """
    N_times = len(tlist)
    energies = energy_eigs(L)
    ct = int(L/2)

    #Rescales tlist, in case J is different from 1
    tlist = J*tlist

    if draw==None:
        draw = ["position", "site_probabilities", "sites_occupations", "eigen_probs", "probed_site_particles", "probed_site_occ",
		 "energy", "parity", "entropy_rho1", "bosonicness", "symmetries", "center_current"]

    
    def newfig(x=50,y=50,h=700, b=525):    #horizontal and vertical positions, height and base size of the figures
        fig = plt.figure()
        if figure_position==True:
            fig.canvas.manager.window.setGeometry(x, y, h, b)
            #This is useful when plotting with Linux, that otherwise scatters figures
            #around. If False, then the default positioning is used
        return fig

    #Detault font sizes
    _fs_default = {
        "title": 15,
        "axes": 13,     # xlabel/ylabel
        "ticks": 10,
        "legend": 10,
        "text": 13,     # plt.text / ax.text
        "cbar": 12,     # colorbar label
    }
    fs = dict(_fs_default)
    
    #Setting custom font sizes if given
    if font_sizes is not None:
        if not isinstance(font_sizes, dict):
            raise TypeError("font_sizes must be a dict or None.")
        unknown_entry = set(font_sizes) - set(_fs_default)
        if unknown_entry:
            raise ValueError(f"Unknown font_sizes keys: {sorted(unknown_entry)}. "
                             f"Allowed: {sorted(_fs_default)}")
        #If no mistake, this updates the font size with the custom one
        fs.update(font_sizes)
    
    def _style_current_axes():
        """Apply tick/label sizes to current axes (plt.gca())."""
        ax = plt.gca()
        ax.tick_params(axis="both", which="both", labelsize=fs["ticks"])
        return ax

    #Custom labels and titles with given font sizes
    def _xlabel(s):
        plt.xlabel(s, fontsize=fs["axes"])
        _style_current_axes()

    def _ylabel(s):
        plt.ylabel(s, fontsize=fs["axes"])
        _style_current_axes()

    def _xlabel_ax(ax, s):
        ax.set_xlabel(s, fontsize=fs["axes"])
        ax.tick_params(axis="both", which="both", labelsize=fs["ticks"])

    def _ylabel_ax(ax, s):
        ax.set_ylabel(s, fontsize=fs["axes"])
        ax.tick_params(axis="both", which="both", labelsize=fs["ticks"])

    def _text(s):
        plt.text(s, fontsize=fs["text"])
        _style_current_axes()

    def _title(s):
        plt.title(s, fontsize=fs["title"])
        _style_current_axes()

    def _legend(*args, **kwargs):
        kwargs.setdefault("fontsize", fs["legend"])
        plt.legend(*args, **kwargs)
        _style_current_axes()
    
	
    part_colors = ['r','b','g','k', 'm', 'c']
	
    
	
    if "position" in draw or "positions" in draw:
        legend = []
        newfig()
        for n in range(1,N+1):
            plt.plot(tlist, res[f"x{n}"], part_colors[n-1])
            legend.append(f"Particle {n}")
        _xlabel(r"$Jt$")
        _ylabel(r"$\langle x\rangle(t)$")
        plt.ylim([0.9,L])
        if N>1:
            _legend(legend)
        plt.tight_layout()
            

    #Standard deviation of the position (spread of the wavepacket)
    if "spread" in draw:
        for n in range(1,N+1):
            newfig()
            plt.plot(tlist, res[f"sigma{n}"])
            _xlabel(r"$Jt$")
            _ylabel(r"$\sigma_x$")
            if titles==True:
                _title(f"Standard deviation of the position for particle {n}")
            plt.tight_layout()
    
	
    if "sites_probabilities" in draw:
        for n in range(1,N+1):
            p_fock = res[f"P_fock{n}"]
            newfig()
            for k in range(L):
                plt.plot(tlist, p_fock[k])
            _legend(range(1,L+1))
            _xlabel(r"$Jt$")
            _ylabel(r"$p_n(t)$")
            if titles==True:
                _title(f"Site occupation probabilities for particle {n}")
            plt.tight_layout()
	
	
    if "sites_occupations" in draw:
        newfig()
        for l in range(L):
            p_occ = res[f"site_occ{l}"]
            plt.plot(tlist, p_occ[0])
        _legend(range(1,L+1))
        _xlabel(r"$Jt$")
        _ylabel(r"$\langle N_{site}\rangle(t)$")
        plt.tight_layout()
        if titles==True:
            _title("Total occupation of each lattice site")
        plt.tight_layout()
	
	
    if "eigenstates_occupations" in draw:
        newfig()
        legend = []
        for l in range(L):
            p_occ = res[f"eigen_occ{l}"]
            plt.plot(tlist, p_occ[0])
            legend.append(fr"$|E_{l+1}\rangle$")
        _legend(legend)
        _xlabel(r"$Jt$")
        _ylabel(r"$\langle N_{eig}\rangle(t)$")
        if titles==True:
            _title("Total occupation of each energy eigenstate")
        plt.tight_layout()
	
	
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
            _legend(legend, loc="right")
            _xlabel(r"$Jt$")
            _ylabel("Probability")
            if titles==True:
                _title(f"Energy eigenstates probabilities for particle {n}")
            plt.tight_layout()
				
    
	
    if "probed_site_particles" in draw and isinstance(probed_n, int):
        newfig()
        legend = []
        for n in range(1,N+1):
            p_fock = res[f"P_fock{n}"]
            plt.plot(tlist, p_fock[probed_n], part_colors[n-1])
            legend.append(f"Particle {n}")
        _xlabel(r"$Jt$")
        _ylabel(r"$p_{probed}^{(n)}(t)$")
        _legend(legend)
        plt.tight_layout()
        if titles==True:
            _title("Probability of being in the probed site for each particle")
        plt.tight_layout()
		


    if ("probed_site_occupation" in draw or "probed_site_occ" in draw or "occ_probed" in draw) and isinstance(probed_n, int):
        newfig()
        legend = []
        plt.plot(tlist, res["occ_probed"])
        plt.tight_layout()
        _xlabel(r"$Jt$")
        if probed_n==ct:
            _ylabel(r"$\langle N_c\rangle$")
        else:
            _ylabel(rf"$\langle N_{probed_n+1}\rangle$")
        plt.ylim([-0.05,N*1.05])
        if titles==True:
            _title("Occupation of the probed site")
        plt.tight_layout()
    
	
    #Draws occupation number superimposed to parity
    if "occ_probed_parity" in draw or "parity_occ_probed" in draw and isinstance(probed_n, int):
        for n in range(1,N+1):
            fig = newfig()
            ax1 = fig.add_subplot(111)
            line1, = ax1.plot(tlist, res[f"even{n}"], 'r', label="Even subspace")
            line2, = ax1.plot(tlist, res[f"odd{n}"], 'g--', label="Odd subspace")
            ax1.set_ylim([-0.05,1.05])
            _xlabel(r"$Jt$")
            _ylabel("Subspace probability")
            

            ax2 = ax1.twinx()
            line3, = ax2.plot(tlist, res["occ_probed"], 'k', lw=0.8, label="Probed site occupation")
            #ax2.set_ylabel("Occupation")
            _ylabel("Occupation")
            ax2.set_ylim([-0.05*N, 1.05*N])

            lines = [line1, line2, line3]
            labels = [l.get_label() for l in lines]
            _legend(lines, labels, loc="right")

            if titles==True:
                _title(f"Parity and occupation of the probed site for particle {n}")
            plt.tight_layout()
            
	
	
    if "energy" in draw or "energies" in draw:
        for n in range(1,N+1):
            newfig()
            plt.plot(tlist, res[f"energy{n}"])
            _xlabel(r"$Jt$")
            _ylabel(fr"$\langle E_{n} (t) \rangle $")
            if titles==True:
                _title(f"Energy of particle {n}")
            plt.tight_layout()
		
		
		
    if "parity" in draw:
        for n in range(1,N+1):
            newfig()
            plt.plot(tlist, res[f"even{n}"], 'r')
            plt.plot(tlist, res[f"odd{n}"], 'g--')
            plt.ylim([-0.05,1.05])
            _xlabel(r"$Jt$")
            _ylabel("Probability")
            _legend([f"Even subspace (particle {n})", f"Odd subspace (particle {n})"])
            plt.tight_layout()
	
	
    if "parity_op" in draw:
        for n in range(1,N+1):
            newfig()
            plt.plot(tlist, res[f"Parity_op{n}"])
            _xlabel(r"$Jt$")
            _ylabel(r"$\langle \Pi\rangle$")
            if titles==True:
                _title(f"Parity of particle {n}")
            plt.tight_layout()

    
    if "entropy_tot" in draw or "entropy" in draw:
        newfig()
        plt.plot(tlist, res["entropy"])
        _xlabel(r"$Jt$")
        _ylabel(r"$S(t)$")
        if titles==True:
            _title(r"Von Neumman entropy of $\rho$")
        plt.tight_layout()
	
	
    if "entropy_rho1" in draw:
        newfig()
        plt.plot(tlist, res["entropy_rho1"])
        _xlabel(r"$Jt$")
        _ylabel(r"$\mathcal{E}(t)$")
        if titles==True:
            _title(r"Von Neumman entropy of $\rho_1$")
        if "average_entanglement" in draw:
            plt.text(0.8, 0.15, rf"$L={L}$",  transform=plt.gca().transAxes, fontsize = fs["text"], verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        plt.tight_layout()

    if "entropy_rho2" in draw:
        newfig()
        plt.plot(tlist, res["entropy_rho1"])
        _xlabel(r"$Jt$")
        _ylabel(r"$S(\rho_2)$")
        if titles==True:
            _title(r"Von Neumman entropy of $\rho_2$")
        plt.tight_layout()
	
	
    if "bosonicness" in draw and "bosonicness" in res:
        newfig()
        bosonicness = res["bosonicness"]
        plt.plot(tlist, bosonicness)
        plt.ylim([-0.05,1.05])
        _xlabel(r"$Jt$")
        _ylabel("Bosonicness")
        if titles==True:
            _title(r"Bosonicness: $\frac{1}{2}(1+P_{12})$")
        plt.tight_layout()
            
	
	
    if N==3 and "symmetries" in draw:
        newfig()
        plt.plot(tlist, res["boson_sub"], 'r')
        plt.plot(tlist, res["fermion_sub"], 'b')
        plt.plot(tlist, res["immanon_sub"], 'g')
        _xlabel(r"$Jt$")
        _ylabel("Probability")
        _legend(["boson", "fermion", "(2,1)-immanon"], loc=[0.55,0.6])
        plt.tight_layout()
		
	
    if "center_current" in draw:
        newfig()
        plt.plot(tlist, res["ct_current"])
        _xlabel(r"$Jt$")
        _ylabel(r"$j_c$")
        if titles==True:
            _title("Current from the central site")
        plt.tight_layout()
	
	
    if "center_current_var" in draw:
        newfig()
        plt.plot(tlist, res["ct_current_var"])
        if titles==True:
            _title("Variance of the current from the central site")
        _xlabel(r"$Jt$")
        _ylabel(r"$\langle j_c\rangle^2 - \langle j_c^2\rangle$")
        plt.tight_layout()
	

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

        ax = two_particles_matrix(L, tlist, prob_matrix, fig, fs)
        plt.sca(ax)
        _xlabel('Particle 2 site')
        _ylabel('Particle 1 site')
        if titles==True:
            _title('Two-Particle Site Occupation Probability')


    
        
    #Two eigenstates matrix
    if N==2 and "two_eigen_matrix" in draw:
        prob_matrix = res["two_eigen_matrix"]
        fig = newfig()
        ax = two_particles_matrix(L, tlist, prob_matrix, fig, fs)
        plt.sca(ax)
        _xlabel('Particle 2 eigenstate')
        _ylabel('Particle 1 eigenstate')
        if titles==True:
            _title('Two-Particle Eigenstate Probability')
        
    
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
def two_particles_matrix(L, tlist, prob_matrix, fig, fs = None):
        N_times = len(tlist)
        dt = tlist[1]-tlist[0]

        if fs is None:
            fs = {"title": 18, "axes": 14, "ticks": 12, "legend": 12, "text": 12, "cbar": 12}

        bottom = -0.08*(fs["axes"]/14)   #Adjusts bottom of the figure so that slider does not overlap with axis labels
        fig.subplots_adjust(bottom=bottom)


        #Create figure and first image
        ax = fig.add_subplot(111)
        plt.subplots_adjust(bottom=0.25)  # leave space for slider
        im = ax.imshow(prob_matrix[0], origin='lower', cmap='summer', interpolation='nearest')

        #Colorbar
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Probability", fontsize=fs.get("cbar", fs["axes"]))
        cbar.ax.tick_params(labelsize=fs["ticks"])

        #Time text
        text_time = ax.text(1.22, -0.18, f't = {tlist[0]:.1f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=fs["text"])

        #Modifying the ticks on axis x and y so that they go from 1 to L
        ax.set_xticks(np.arange(L))
        ax.set_xticklabels(np.arange(1, L+1))
        ax.set_yticks(np.arange(L))
        ax.set_yticklabels(np.arange(1, L+1))


        #Probability values text
        texts = []
        for i in range(L):
            for j in range(L):
                txt = ax.text(j, i, f'{prob_matrix[0, i, j]:.3f}', ha='center', va='center', color='black', fontsize=9)
                texts.append(txt)

        #Slider setup
        slider_bottom = - 0.08 * (fs["axes"]/14)   #scales with axes font size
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
