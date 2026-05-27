import numpy as np
import matplotlib.pyplot as plt

# --- 1.
w_true = np.array([0, 2.5, -0.5])

x1_range = np.arange(-1, 1.05, 0.05)
x2_range = np.arange(-1, 1.05, 0.05)
x1, x2 = np.meshgrid(x1_range, x2_range)
x1_flat = x1.flatten()
x2_flat = x2.flatten()
ones = np.ones_like(x1_flat)
Phi_all = np.column_stack((ones, x1_flat**2, x2_flat**3))

def generate_datasets(variances):
    master = {}
    for variance in variances:
        sigma = np.sqrt(variance)
        t_clean = Phi_all @ w_true
        noise = np.random.normal(0, sigma, size=len(Phi_all))
        master[variance] = t_clean + noise
    return master

def step1(master, variances):
    fig, axes = plt.subplots(
        1, 3, 
        figsize=(20,5),
        subplot_kw={'projection': '3d'}
    )
    axes = axes.flatten()
    plt.suptitle(r"Generated trainging data with different noise levels ($\sigma^2$)")
    for i, variance in enumerate(variances):
        ax = axes[i]
        t = master[variance]
        ax.scatter(x1_flat, x2_flat, t, s=2)
        ax.set_title(rf"$\sigma^2 = {variances[i]}$")
    fig.savefig("task2.1.png")
    plt.close(fig)

# --- 2. 
def step2(master, variance, scenario=1):
    t = master[variance]
    # ==========================================
    # SCENARIO 1: Standard Split (|x1| > 0.3 or |x2| > 0.3)
    # ==========================================
    test_mask_1 = ((np.abs(x1_flat) > 0.3) | (np.abs(x2_flat) > 0.3))
    
    x1_test = x1_flat[test_mask_1]
    x2_test = x2_flat[test_mask_1]
    
    # Train split
    Phi_train_1 = Phi_all[~test_mask_1]
    t_train_1 = t[~test_mask_1]
    
    # Test split + extra noise
    Phi_test = Phi_all[test_mask_1]
    t_test_base = t[test_mask_1]
    
    sigma = np.sqrt(variance)
    sigma_extra = 0.25 * sigma
    noise_extra_2 = np.random.normal(0, sigma_extra, size=len(t_test_base))
    t_test_noisy = t_test_base + noise_extra_2
    
    # ==========================================
    # SCENARIO 2: Biased & Downsampled Split
    # ==========================================
    biased_mask = ((x1_flat > 0.3) & (x2_flat> 0.3))
    biased_indices = np.where(biased_mask)[0]
    
    # Train split
    original_train_size = np.sum(~test_mask_1)
    downsampled_size = int(original_train_size * 0.075)
    downsampled_size = min(downsampled_size, len(biased_indices))
    
    chosen_train_indices = np.random.choice(biased_indices, size=downsampled_size, replace=False)
    train_mask_2 = np.zeros_like(x1_flat, dtype=bool)
    train_mask_2[chosen_train_indices] = True
    
    Phi_train_2 = Phi_all[train_mask_2]
    t_train_2 = t[train_mask_2]

    if scenario == 1:
        return x1_test, x2_test, Phi_test, t_test_noisy, Phi_train_1, t_train_1
    else:
        return x1_test, x2_test, Phi_test, t_test_noisy, Phi_train_2, t_train_2

# --- 3.
def step3(Phi_train, Phi_test, t_train, t_test_noisy):
    w_ML = np.linalg.pinv(Phi_train.T @ Phi_train) @ Phi_train.T @ t_train
    N_train = len(t_train)
    diff_train = t_train - (Phi_train @ w_ML)
    beta_ML_inv = 1 / N_train * np.sum(diff_train**2)
    beta_ML = 1 / beta_ML_inv
    
    t_pred_test = Phi_test @ w_ML
    
    MSE = np.mean((t_pred_test - t_test_noisy)**2)
    return w_ML, MSE


# --- 4. 
def step4(variance, alphas, scenario, Phi_train, Phi_test, t_train, t_test_noisy, x1_test, x2_test, w_ML):
    beta = 1 / variance

    fig, axes = plt.subplots(
        1, len(alphas), 
        figsize=(18, 6), 
        subplot_kw={'projection': '3d'}
    )
    axes = axes.flatten()

    mu_ML = (Phi_test @ w_ML).flatten()

    for i, alpha in enumerate(alphas):
        SN_inv = alpha * np.eye(3) + beta * (Phi_train.T @ Phi_train)
        SN = np.linalg.inv(SN_inv) # (3,3)

        mN = beta * (SN @ Phi_train.T) @ t_train.flatten() # (3,3) @ (3, TRAIN) @ (TRAIN, 1) = (3, 1)

        mu_N = (Phi_test @ mN).flatten()
        mse_bayes = np.mean((mu_N - t_test_noisy.flatten())**2)
        #print(f"Alpha: {alpha}, Bayes MSE: {mse_bayes}")

        sigma_squared_N = (1 / beta) + np.sum((Phi_test @ SN) * Phi_test, axis = 1)
        std_N = np.sqrt(sigma_squared_N)

        ax = axes[i]

        lbl = "data" if i == 0 else ""
        ax.scatter(x1_test, x2_test, t_test_noisy, alpha=0.1, color="blue", s=5, label=lbl)
        ax.set_title(rf"$\alpha = {alpha}$")

        # Uncomment to see actual prediction plane
        surf_bayes = ax.plot_trisurf(x1_test, x2_test, mu_N, cmap="autumn", alpha=0.8)

        surf_ML = ax.plot_trisurf(x1_test, x2_test, mu_ML, cmap="winter", alpha=0.6)

        # Plotta den övre gränsen för osäkerhet
        ax.plot_trisurf(x1_test, x2_test, mu_N + std_N, color='gray', alpha=0.2)
        # Plotta den nedre gränsen
        ax.plot_trisurf(x1_test, x2_test, mu_N - std_N, color='gray', alpha=0.2)

        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
        ax.set_zlabel("t")
    fig.suptitle(rf"Bayesian Linear Regression. Scenario {scenario}, $\sigma^2= {variance}$")
    fig.legend()
    fig.savefig(f"task2.4_scenario{scenario}_variance={variance}.png")
    plt.close(fig)

def step6(variance, alphas, Phi_train, t_train, Phi_test, t_test_noisy):
    beta = 1.0 / variance
    
    for alpha in alphas:
        # Posterior math
        SN_inv = alpha * np.eye(Phi_train.shape[1]) + beta * (Phi_train.T @ Phi_train)
        SN = np.linalg.inv(SN_inv)
        mN = beta * (SN @ Phi_train.T) @ t_train

        # Training data predictions nad variance
        mu_train = (Phi_train @ mN).flatten()
        t_train_flat = t_train.flatten()
        mse_train = np.mean((mu_train - t_train_flat)**2)

        # Empirical variance of training errors
        emp_var_train = np.var(mu_train - t_train_flat)
        # Theoretical predicitive posterior variance for training
        post_var_train = (1.0 /beta) + np.sum((Phi_train @ SN) * Phi_train, axis=1)
        mean_post_var_train = np.mean(post_var_train)

        # Test data predicitons & variance
        mu_test = (Phi_test @ mN).flatten()
        t_test_flat = t_test_noisy.flatten()
        mse_test = np.mean((mu_test - t_test_flat)**2)

        # Empirical variance of test errors
        emp_var_test = np.var(mu_test - t_test_flat)
        # Theoretical predicitive posterior variance for test
        post_var_test = (1.0 / beta) + np.sum((Phi_test @ SN) * Phi_test, axis=1) 
        mean_post_var_test = np.mean(post_var_test)
        print(f" Alpha: {alpha}")
        print(f"[TRAIN] MSE: {mse_train:.4f} | Emp Error Var: {emp_var_train:.4f} | Mean Post Var: {mean_post_var_train:.4f}")
        print(f"[TEST] MSE: {mse_test:.4f} | Emp Error Var: {emp_var_test:.4f} | Mean Post Var: {mean_post_var_test:.4f}")



if __name__ == "__main__":
    variances = [0.3, 0.6, 1.2]
    alphas = [0.2, 0.8, 2.0] # Uncertainty
    master_data = generate_datasets(variances)
    step1(master_data, variances)

    for scenario in [1, 2]:
        print(f"Scenario {scenario}:")
        for i, variance in enumerate(variances):
            x1_test, x2_test, Phi_test, t_test_noisy, Phi_train, t_train = step2(master_data, variance, scenario)

            w_ML, mse_ml = step3(Phi_train, Phi_test, t_train, t_test_noisy)

            step4(variance, alphas, scenario, Phi_train, Phi_test, t_train, t_test_noisy, x1_test, x2_test, w_ML)
            step6(variance, alphas, Phi_train, t_train, Phi_test, t_test_noisy)


