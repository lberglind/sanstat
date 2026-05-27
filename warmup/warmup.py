import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal, norm
from math import floor, sqrt, ceil

alpha = 4
sample_sizes = [3, 10, 20, 100]

w0 = -1.2
w1 = 0.9
mu = 0
variances = [0.1, 0.2, 0.4, 2]
true_variance = 0.2
noise_dist = multivariate_normal(mu, true_variance)

def epsilon_func(x, size=1):
    epsilon = noise_dist.rvs(size=size)
    return w0 + w1 * x + epsilon

def D_training(num_samples):
    x_pool = np.arange(-1, 1.01, 0.01)
    x_samples = np.random.choice(x_pool, size=num_samples, replace=False)
    x_samples = np.sort(x_samples)
    t_samples = epsilon_func(x_samples, num_samples)
    return list(zip(x_samples, t_samples))

def D_testing():
    x_left = np.arange(-1.5, -1.0, 0.1)
    x_right = np.arange(1.1, 1.6, 0.1)
    x_values = np.concatenate([x_left, x_right]) 
    t_values = epsilon_func(x_values, len(x_values))
    return x_values, t_values
x_test, t_test = D_testing() 
master_training_sets = {
    size: D_training(size) for size in sample_sizes
}


# --- 1. Set the prior distribution over w with alpha = 2
# p(w) = N(w|0,α^(−1)I)
alphas = [0.5, 2, 4]
start_assumption = [0, 0]

# Set up the axis
x_axis = np.linspace(-2.0, 2.0, 100)
y_axis = np.linspace(-2.0, 2.0, 100)
# w0arr is 2D matrix of w0axis: [w0axis, w0axis, w0axis]. Same for w1arr but transponate
w0arr, w1arr = np.meshgrid(x_axis, y_axis)

# Combine them on top of eachother. 3D matrix. Each cell from above contains a vector (w0, w1)
grid = np.dstack((w0arr, w1arr))

def doRest(alpha, variance, master_training_sets):
    # --- 2.

    rows = floor(sqrt(len(master_training_sets)))
    cols = ceil(len(master_training_sets)/rows)

    fig2, axes2 = plt.subplots(rows, cols, figsize=(15,5))
    axes2 = axes2.flatten()
    fig3, axes3 = plt.subplots(rows, cols, figsize=(15,5))
    axes3 = axes3.flatten()
    fig4, axes4 = plt.subplots(rows, cols, figsize=(15,5))
    axes4 = axes4.flatten()
    fig5, axes5 = plt.subplots(rows, cols, figsize=(15,5))
    axes5 = axes5.flatten()
    fig6, axes6 = plt.subplots(rows, cols, figsize=(15,5))
    axes6 = axes6.flatten()

    for i, sample_size in enumerate(master_training_sets):
        xt = master_training_sets[sample_size]
        x_samples = np.array([item[0] for item in xt])
        t_samples = np.array([item[1] for item in xt])

        likelihood = 1
        predictions = w0arr[:, :, np.newaxis] + w1arr[:, :, np.newaxis] * x_samples
        log_likelihood_grid = norm.logpdf(t_samples, loc=predictions, scale=np.sqrt(variance))
        total_log_likelihood = np.sum(log_likelihood_grid, axis=2)
        likelihood = np.exp(total_log_likelihood)

        ax = axes2[i]
        contour = ax.contourf(w0arr, w1arr, likelihood, 100, cmap="jet")
        fig2.colorbar(contour, ax=ax, label="Probability")
        ax.set_title(f"samples size = {sample_size}")
        ax.set_xlabel(r"$w_0$")
        ax.set_ylabel(r"$w_1$")

        # --- 3.
        precision = 1/variance
        # gaussian_posterior = norm(mN, SN)
        ones = np.ones(len(xt))
        #x_samples = [p[0] for p in xt]
        #t_samples = [p[1] for p in xt]
        design_matrix = np.vstack((ones, x_samples)).T # (SAMPLES, 2)

        SN_inv = alpha * np.eye(2) + precision * (design_matrix.T @ design_matrix)
        SN = np.linalg.inv(SN_inv) # (2,2)

        mN = precision * (SN @ design_matrix.T) @ t_samples # (2,2) @ (2, SAMPLES) @ (SAMPLES, 1) = (2, 1)

        gaussian_posterior = multivariate_normal(mN, SN)
        ax = axes3[i]

        contour = ax.contourf(w0arr, w1arr, gaussian_posterior.pdf(grid), 100, cmap="jet")
        fig3.colorbar(contour, ax=ax, label="Probability")
        ax.set_title(f"samples size = {sample_size}")
        ax.set_xlabel(r"$w_0$")
        ax.set_ylabel(r"$w_1$")

        # --- 4.
        # Draw 5 concrete combinations of the weights from our current posterior belief
        w_samples = gaussian_posterior.rvs(size=5)
        ax = axes4[i]

        # Plot the 5 randomly drawn linear functions
        for j, w in enumerate(w_samples):
            y_plot = w[0] + w[1] * x_axis
            ax.plot(x_axis, y_plot, alpha=0.7, linestyle="--", label="Model Sample" if j == 0 else "")

        # Plot ALL test samples (true underlying data distribution)
        ax.plot(x_test, t_test, color="black", linewidth=2, label="True Function / Test Data")

        # Scatter only specific training samples used in this iteration
        ax.scatter(x_samples, t_samples, color="blue", marker="o", s=40, label="Training Data")
        ax.set_xlabel("x")
        ax.set_ylabel("t")
        ax.set_title(f"Sample size = {sample_size}")
        ax.legend()

        # --- 5.
    
        Phi_test = np.vstack((np.ones(len(x_test)), x_test)).T
    
        # (1,2) @ (2, SAMPLES) = (1, SAMPLES)
        # (SAMPLES, 1)
        muN = (Phi_test @ mN).flatten()
    
        # (SAMPLES, 2) @ (2,2) @ (2, SAMPLES) = (SAMPLES, SAMPLES)
        variances = 1/precision + np.sum((Phi_test @ SN) * Phi_test, axis=1)
        stdvs = np.sqrt(variances) 
    
        ax = axes5[i]
        ax.plot(x_test, muN, color="red", label="Predictive mean")
        ax.fill_between(x_test, muN - stdvs, muN + stdvs, color="gray", alpha=0.3, label=r"$\pm 1$ Std. Dev.")
        #ax.errorbar(x_test, t_test, yerr=stdvs, alpha=0.5, label="Error")
    
        # Scatter true test samples in the background
        ax.scatter(x_test, t_test, marker="o", color="blue", s=10, alpha=0.5, label="True Test Samples")
        ax.set_xlabel("x")
        ax.set_ylabel("t")
        ax.set_title(f"Sample size = {sample_size}")
        ax.legend()
    
        # --- 6.
        # (2, S) @ (S, 2) = (2, 2) -> (2,2) @ (2,S) = (2,S) -> (2,S) @ (S, 1) = (2,1)
        w_ML = np.linalg.inv(design_matrix.T @ design_matrix) @ design_matrix.T @ t_samples
        print(w_ML)
        y_ML = Phi_test @ w_ML
    
        ax = axes6[i]
    
        #plt.plot(x_test, y_ML, label="w_ML prediction", linestyle="--")
        ax.plot(x_test, muN, color="red", label="Bayesians predictive mean")
        #ax.errorbar(x_test, t_test, yerr=stdvs, alpha=0.5, label="Error")
        ax.fill_between(x_test, muN - stdvs, muN + stdvs, color="gray", alpha=0.3, label=r"$\pm 1$ Std. Dev.")
    
        ax.plot(x_test, y_ML, linestyle="--", color="black", label="ML-prediktion")
        ax.legend()
    
        # Scatter true test samples in the background
        ax.scatter(x_test, t_test, marker="o", color="blue", s=10, alpha=0.5, label="True Test Samples")
        ax.set_xlabel("x")
        ax.set_ylabel("t")
        ax.set_title(f"Sample size = {sample_size}")
        ax.legend()
    
    fig2.suptitle(rf"How well each $(w_0, w_1)$ pair explains different sample sizes. ($\alpha = {alpha}, \sigma^2 = {variance}$)")
    fig2.tight_layout(h_pad=1.5, w_pad=0)
    fig2.savefig(f"task1.2_alpha={alpha}_variance={variance}.png")
    plt.close(fig2)
    
    fig3.suptitle(rf"Posterior: Probability Density Distribution for weights $w$, given observed data. ($\alpha = {alpha}, \sigma^2 = {variance}$)")
    fig3.tight_layout(h_pad=1, w_pad=0)
    fig3.savefig(f"task1.3_alpha={alpha}_variance={variance}.png")
    plt.close(fig3)
    
    
    # --- 4.
    fig4.suptitle(rf"Model Samples from Posterior. ($\alpha = {alpha}, \sigma^2 = {variance}$)")
    fig4.savefig(f"task1.4_alpha={alpha}_variance={variance}.png")
    plt.close(fig4)
    
    fig5.suptitle(rf"Bayesian Predictive Distribution with Uncertainty Profiles. ($\alpha = {alpha}, \sigma^2 = {variance}$)")
    fig5.savefig(f"task1.5_alpha={alpha}_variance={variance}.png")
    plt.close(fig5)
    
    fig6.suptitle(rf"Bayesian Predictive Distribution with ML prediction. ($\alpha = {alpha}, \sigma^2 = {variance}$)")
    fig6.savefig(f"task1.6_alpha={alpha}_variance={variance}.png")
    plt.close(fig6)



rows = floor(sqrt(len(alphas)))
for variance in variances:
    fig1, axes1 = plt.subplots(rows, ceil(len(alphas)/rows), figsize=(15,5))
    axes = axes1.flatten()
    for i, alpha in enumerate(alphas):
        prior = multivariate_normal(start_assumption, (1 / alpha) * np.eye(2))



        # Fördelning och rutnät. Skapar höjdvärden genom pdf.
        # Beräknar multivariata normalfördelningen på varje cell i grid
        # Vi räknar hur väl varje tänkbar kombination av w0 och w1 stämmer överens med startgissningen prior.
        W_prior_pdf = prior.pdf(grid) # Matris med tal som säger hur hög kullen är i varje punkt
        # W_posterior_pdf = likelihood_pdf * W_prior_pdf


        ax = axes1[i]
        ax.set_title(rf"$\alpha = {alpha}$")
        contour = ax.contourf(w0arr, w1arr, W_prior_pdf, 100, cmap="jet") # Visualisering av sannolikheten för prior
        fig1.colorbar(contour, ax=ax, label="Probability")
        ax.axis('equal')
        ax.set_xlabel("Value of w0")
        ax.set_ylabel("Value w1")

        doRest(alpha, variance, master_training_sets)

    fig1.suptitle(rf"Probability of different weights based on the prior $(w_0,w_1) = (0,0)$ for different alphas. ($\sigma^2 = {variance}$)")
    fig1.tight_layout(h_pad=0, w_pad=4.0)
    fig1.savefig(f"task1.1_variance={variance}.png")
    plt.close(fig1)
