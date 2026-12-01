# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Sensitivity analysis of a cooled CSTR
#
# **CHME 5137, homework after Lecture 15 (October 30, 2026).** In class we ran SALib on
# someone else's model, the electric-car battery. Here you run the whole workflow yourself,
# on a reactor.
#
# *Written for 2026 by Claude Code (Claude Opus 5.5) and checked by Prof. West.*
#
# ---
#
# A **continuous stirred-tank reactor (CSTR)** is a tank with liquid flowing in and out. A
# stirrer keeps the contents well mixed, so the outgoing liquid has the same temperature and
# composition as the liquid in the tank. Water flows through a separate jacket around the tank
# and exchanges heat with it. At **steady state**, the temperature and composition stay constant
# while liquid continues to flow.
#
# The feed contains A, which can turn into B and back again ($\mathrm{A} \rightleftharpoons
# \mathrm{B}$). The forward reaction releases heat, so we call it **exothermic**. The model
# returns the reactor temperature $T$ in kelvin and the **conversion** $X$, the fraction of the
# incoming A consumed. For example, $X=0.70$ means 70% of the A entering the tank is consumed.
#
# - **Kinetics** tells us how fast the reaction proceeds. At low temperatures, little A reacts
#   in the time the liquid spends in the tank (its *residence time*).
# - **Equilibrium** tells us how far the reaction can go at a given temperature. Warming the
#   reactor speeds up the approach to equilibrium, but higher temperatures favor A over B for
#   this exothermic reaction, lowering the equilibrium conversion.
#
# The model is provided. Start with the function's **Arguments** and **Returns** and the input
# table below. The code comments explain how the model calculates conversion at each trial
# temperature and finds where the heat entering and leaving the tank balances. The coolant
# temperature `T_cool` is an input. The reactor temperature $T$ is an output that also depends
# on the heat from the reaction, the feed temperature and the rate of heat transfer through the
# jacket. Assume the reactor contents never boil at the temperatures considered. The jacket
# contains water at atmospheric pressure.
#
# ### How to work
#
# - **Use SALib 1.6.** The first code cell prints the installed version. See the repository
#   README or the top of the Lecture 15 notebook for installation help.
# - **Use the Lecture 15 examples.** The Morris and Sobol sections show how to sample inputs,
#   run the model, and analyze the outputs in SALib.
# - **Use `seed=2026`** wherever SALib takes a seed, so that your numbers can be compared with
#   other people's.
# - **Commit as you go.** After each numbered task, commit the `.ipynb` and its paired `.py`
#   together and push. Before your final commit, use **Restart & Run All** and check the results.
# - **Answer the questions in words**, in the markdown cells marked *Answer*. A sentence or
#   two each.

# %%
from importlib.metadata import version
import time
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['figure.figsize'] = [5, 3]
print('SALib', version('SALib'))

# %% [markdown]
# ## The model

# %%
R = 8.314  # gas constant, J/mol/K


def cstr_steady_state(log10_A=9.1, Ea=80e3, dH=-60e3, dS=-146.0,
                      tau=600.0, T_feed=310.0, T_cool=365.0,
                      U=500.0, area=6.0, C_feed=3000.0,
                      rho_cp=1.7e6, W_stir=1000.0):
    """
    Steady state of a jacketed CSTR running the reversible, exothermic,
    first-order liquid-phase reaction A <=> B.

    Arguments, all in SI units:
        log10_A  log10 of the forward pre-exponential factor (A in 1/s)
        Ea       forward activation energy, J/mol
        dH       enthalpy of reaction, J/mol (negative: exothermic)
        dS       entropy of reaction, J/mol/K
        tau      residence time V/q, s
        T_feed   feed temperature, K
        T_cool   coolant temperature in the jacket, K (the jacket is well mixed)
        U        overall heat-transfer coefficient, W/m2/K
        area     heat-transfer area of the jacket, m2
        C_feed   concentration of A in the feed, mol/m3 (no B in the feed)
        rho_cp   volumetric heat capacity of the liquid, J/m3/K
        W_stir   power the stirrer puts into the liquid, W

    Returns:
        X        conversion of A, between 0 and 1
        T        reactor temperature, K
    """
    V = 1.0          # reactor volume, m3
    q = V / tau      # volumetric flow rate, m3/s

    # We don't know the reactor temperature yet, so try every temperature
    # from 250 K to 700 K, in steps of 0.1 K, all at once (NumPy arrays).
    T = np.linspace(250.0, 700.0, 4501)

    # Kinetics: the forward rate constant, from Arrhenius.
    k_f = 10**log10_A * np.exp(-Ea / (R * T))
    # Thermodynamics: K = k_f / k_r, and -RT ln K = dG = dH - T dS.
    K = np.exp(dS / R - dH / (R * T))
    k_r = k_f / K

    # Mole balance on A at steady state, in = out + reacted:
    #     q C_feed = q C_A + V (k_f C_A - k_r C_B),
    # with C_A = C_feed (1 - X) and C_B = C_feed X. Solved for X:
    X = k_f * tau / (1 + (k_f + k_r) * tau)

    # Energy balance at steady state, in watts. The reaction and stirrer add heat.
    # The feed and jacket terms remove heat when they are cooler than the reactor.
    # A warmer jacket adds heat (the U * area term is then negative).
    heat_released = -dH * q * C_feed * X + W_stir
    heat_removed = q * rho_cp * (T - T_feed) + U * area * (T - T_cool)
    imbalance = heat_released - heat_removed

    # A steady state is a temperature where the imbalance is zero. There can be
    # more than one (ignition and extinction). Take the lowest: it's the one the
    # reactor settles at when it's started up cold.
    crossings = np.nonzero(np.diff(np.sign(imbalance)))[0]
    i = crossings[0]
    # Interpolate between the grid points either side of that crossing.
    fraction = imbalance[i] / (imbalance[i] - imbalance[i + 1])
    T_ss = T[i] + fraction * (T[i + 1] - T[i])
    X_ss = X[i] + fraction * (X[i + 1] - X[i])
    return X_ss, T_ss


# %% [markdown]
# The **base case** is one reference set of inputs. The ranges describe where you will explore
# the model. Some describe settings or designs you can choose and conditions that can change.
# Others describe how uncertain you are about a property. For Sobol analysis here, the inputs
# vary independently and equal-width intervals within each range are equally likely. For
# `log10_A` this uniform distribution is on the log scale. The rankings depend on these choices.
#
# | Input | Base | Range | Why that range |
# |---|---|---|---|
# | `log10_A` | 9.1 | 8.8 – 9.4 | *task 1(c)* |
# | `Ea` (kJ/mol) | 80 | 78 – 82 | Fitted from rate data, ± 2 kJ/mol |
# | `dH` (kJ/mol) | −60 | −65 – −55 | Heat-of-reaction measurements, ± 5 kJ/mol |
# | `dS` (J/mol/K) | −146 | −153 – −139 | Estimate based on molecular structure |
# | `tau` (s) | 600 | 300 – 1000 | The flow rate the pumps can deliver |
# | `T_feed` (K) | 310 | 290 – 330 | The feed tank is outdoors: winter to summer |
# | `T_cool` (K) | 365 | 320 – 373 | *task 1(c)* |
# | `U` (W/m²/K) | 500 | 300 – 700 | Heat-transfer estimate, ± 40% |
# | `area` (m²) | 6 | 4 – 8 | A design choice: the jacket size |
# | `C_feed` (mol/m³) | 3000 | 2500 – 3500 | The feed specification |
# | `rho_cp` (MJ/m³/K) | 1.7 | 1.6 – 1.8 | The solvent's density × heat capacity |
# | `W_stir` (kW) | 1 | 0.5 – 2 | The stirrer motor |
#
# `base` is a Python dictionary that maps each input name to its reference value. SALib's
# `problem` dictionary lists the input names and their bounds in the same order. In the code,
# use J/mol, J/m³/K and W for the quantities listed in kJ/mol, MJ/m³/K and kW in the table.

# %%
problem = {
    'num_vars': 12,
    'names': ['log10_A', 'Ea', 'dH', 'dS', 'tau', 'T_feed', 'T_cool',
              'U', 'area', 'C_feed', 'rho_cp', 'W_stir'],
    'bounds': [[8.8, 9.4],         # log10_A: see task 1(c)
               [78e3, 82e3],       # Ea, J/mol
               [-65e3, -55e3],     # dH, J/mol
               [-153.0, -139.0],   # dS, J/mol/K
               [300.0, 1000.0],    # tau, s
               [290.0, 330.0],     # T_feed, K
               [320.0, 373.0],     # T_cool, K: see task 1(c)
               [300.0, 700.0],     # U, W/m2/K
               [4.0, 8.0],         # area, m2
               [2500.0, 3500.0],   # C_feed, mol/m3
               [1.6e6, 1.8e6],     # rho_cp, J/m3/K
               [500.0, 2000.0]],   # W_stir, W
}
base = dict(log10_A=9.1, Ea=80e3, dH=-60e3, dS=-146.0, tau=600.0, T_feed=310.0,
            T_cool=365.0, U=500.0, area=6.0, C_feed=3000.0, rho_cp=1.7e6, W_stir=1000.0)

# %% [markdown]
# ## Task 1. The base case, one input at a time
#
# **(a) Worked example.** Run the model with the reference inputs. `**base` passes the values
# by name, as if you had written `log10_A=9.1, Ea=80000, ...` inside the function call. The
# function returns two numbers. The assignment below stores the conversion in `X0` and the
# reactor temperature in `T0`.

# %%
X0, T0 = cstr_steady_state(**base)
print(f'Base case: X = {X0:.3f}, T = {T0:.1f} K')

# %% [markdown]
# **(b)** Vary the coolant temperature from 320 to 400 K in 1 K steps, with everything else
# at its base value. For each temperature, copy `base` and change `T_cool` in the copy.
# For example, `dict(base, T_cool=340)` makes a copy with a coolant temperature of 340 K.
#
# Plot both conversion and reactor temperature against `T_cool`. Mark 373 K, approximately
# the boiling point of water at atmospheric pressure. Label the region above 373 K as **model
# extrapolation**. The equations there still return numbers for liquid coolant, even though water
# would boil. Which coolant temperature at or below 373 K gives the highest conversion? Why does
# the conversion rise and then fall?

# %%
T_cools = np.arange(320.0,401.0,1.0)
Xs = []
Ts = []

for Tc in T_cools:
    X, T = cstr_steady_state(**dict(base, T_cool=float(Tc)))
    Xs.append(X)
    Ts.append(T)
Xs = np.array(Xs)
Ts = np.array(Ts)

##figure
fig, ax1 = plt.subplots()
ax1.plot(T_cools, Xs, 'b-', label='conversion X')
ax1.set_xlabel('coolant temperature $T_{cool}$ (K)')
ax1.set_ylabel('conversion X', color='b')
ax1.axvline(373.0, color='k', linestyle='--', label='water boils at 1 atm')
ax1.axvspan(373.0, 400.0, color='gray', alpha=0.2)
ax1.text(386.5, Xs.min() + 0.08*(Xs.max()-Xs.min()),
         'model\nextrapolation', ha='center')
ax2 = ax1.twinx()
ax2.plot(T_cools, Ts, 'r-', label='reactor T')
ax2.set_ylabel('reactor temperature T (K)', color='r')

plt.title('CSTR vs coolant temperature')
plt.show()

##### opt coolant temp
mask = T_cools <= 373.0
i_opt = np.where(mask)[0][np.argmax(Xs[mask])]
print(f'Best T_cool <= 373 K: {T_cools[i_opt]:.0f} K')
print(f'X = {Xs[i_opt]:.3f}, T = {Ts[i_opt]:.1f} K')

# %% [markdown]
# **Answer:** The conversion first rises as T_cool increases because the reactor warms up, then the Err rate increases, and the rxn gets closer to equilibrium in the available residence time in reactor. At higher reactor temps the exotherm rxn is less favored at equilib, so the equilib conversion fails. The highest conversion at or below 373K is at 367 K, giving X = 0.732

# %% [markdown]
# **(c)** The available cooling water can be as cold as 320 K. Explain why the upper end of
# the `T_cool` range is a physical limit for this model. For `log10_A`, by what factor do you
# multiply or divide $A$ when `log10_A` moves by 0.3 from its base value? Why is a log scale a
# convenient way to express that uncertainty?

# %% [markdown]
# **Answer:**  the upper end of T_cool range, 373K is the normal boiling point of wter at s.t.p. the model assumed liquid coolant with a honstant heat transfer coefficient and no boiling. above 373K water in the jacket would boil, two phase heat transfer and vapor formation would change the real behavior and the model numbers at those higher points would be less accurate than the rest. log10_A moving by +0.3 doubles A, moving by -0.3 halves A. A log scale is convenient because pre exponential factors are unceratin over orders of magnitude and equal changes on a log scale correspond to equal multiplicative factors

# %% [markdown]
# ## Task 2. Running the model on a sample, and local sensitivities
#
# **(a)** SALib gives us a two-dimensional array. Each row is a set of inputs for one model run.
# Its columns follow the order in `problem['names']`, which matches the order of the model's
# arguments. In the example below, `*first_row` passes those values to the model in that order.
# The model uses a temperature array internally to solve for one reactor temperature for that
# row. In the vehicle-to-grid example from class, the model could evaluate all rows at once.
#
# Complete `run_model(sample)`. Loop over the rows and collect the results into two NumPy
# arrays, one for conversion and one for reactor temperature. Keep the outputs in the same
# order as the input rows so you can pass them to SALib later. Test with `test_sample[:5]` and
# check that you get five values in each array and that the first pair matches the example.
# Time the first 1000 rows using `time.perf_counter()` before and after the call. Use the elapsed
# time to estimate how long 10 000 and 100 000 runs would take. Report those estimates and
# explain how you got them in your answer.

# %%
from SALib.sample import sobol as sobol_sample

test_sample = sobol_sample.sample(problem, 128, calc_second_order=False, seed=2026)
first_row = test_sample[0]
X_first, T_first = cstr_steady_state(*first_row)
print(f'First row: X = {X_first:.3f}, T = {T_first:.1f} K')


# %%
def run_model(sample):
    Xs = []
    Ts = []
    for row in sample:
        X, T = cstr_steady_state(*row)
        Xs.append(X)
        Ts.append(T)
    return np.array(Xs), np.array(Ts)

# first 5
X_test, T_test = run_model(test_sample[:5])
print('X_test =', X_test)
print('T_test =', T_test)
print(f'First row check: X = {X_test[0]:.3f}, T = {T_test[0]:.1f} K')

# first 1000
start = time.perf_counter()
X_1000, T_1000 = run_model(test_sample[:1000])
elapsed = time.perf_counter() - start
print(f'Time for 1000 runs: {elapsed:.3f} s')
print(f'Estimated 10,000 runs: {10*elapsed:.1f} s')
print(f'Estimated 100,000 runs: {100*elapsed:.1f} s')

# %% [markdown]
# **Answer:**    the timimg scales linearly with the number of rows because each row is an independant call to the same model.   Time for 1000 runs: 0.263 s
# Estimated 10,000 runs: 2.6 s
# Estimated 100,000 runs: 26.3 s 

# %% [markdown]
# **(b) Local sensitivity.** At the base case, compute the normalised local sensitivity
# $$S_i^\mathrm{local} = \frac{\partial \ln X}{\partial \ln |p_i|}
# \approx \frac{\ln X(p_i(1+\delta)) - \ln X(p_i(1-\delta))}{2\delta}$$
# of the conversion to each input $p_i$. Use $\delta = 0.01$. For each input, make two copies
# of `base`. Multiply that input by 1.01 in one copy and by 0.99 in the other. Run the model with
# each copy and use the two conversions in the formula. For negative inputs such as `dH` and
# `dS`, multiplying by 1.01 makes the value more negative. The sign stays fixed, so the
# derivative is with respect to the log of the input's magnitude.
#
# A sensitivity of +2 means that increasing the magnitude of the input by 1% increases $X$ by
# about 2% near the base case. For `log10_A`, apply the change to the input `log10_A` itself.
# A 1% increase there multiplies $A$ by about 1.23 at the base case.
#
# Print a table sorted by the absolute size of the sensitivities. Which inputs matter most by
# this measure? What does it say about `T_cool`?

# %%
delta = 0.01
local_sens = []

for name in problem['names']:
    hi = base.copy()
    lo = base.copy()
    hi[name] = base[name] * (1.0 + delta)
    lo[name] = base[name] * (1.0 - delta)

    X_hi, _ = cstr_steady_state(**hi)
    X_lo, _ = cstr_steady_state(**lo)

    S_local = (np.log(X_hi) - np.log(X_lo)) / (2.0 * delta)
    local_sens.append((name, S_local))

local_sens.sort(key=lambda item: abs(item[1]), reverse=True)

print(f"{'input':10s} {'S_local':>10s}")
for name, S in local_sens:
    print(f'{name:10s} {S:10.3f}')

# %% [markdown]
# **Answer:** Ea (|S| = 3.53), dH (2.93), log10_A (2.84) and dS (2.64) dominate — they enter the rate and equilibrium constants exponentially, so 1% changes give few-% changes in X. Signs check out: Ea down, log10_A up, dH up (more exothermic >hotter >faster), dS down (lower K).
#
# T_cool is ~0 (+0.26) because the base case (365 K) sits within 2 K of the optimum from Task 1(b) (367 K). At a maximum the derivative is zero, so a local sensitivity can't see its importance — that's the gap global sensitivity will catch. Heat-transfer inputs and W_stir are inert locally (|S| ≤ 0.04) since the reactor is kinetically limited at the base case.

# %% [markdown]
# ## Task 3. Morris screening
#
# Morris screens inputs by taking one-input-at-a-time steps from different starting points.
# Each route through the input grid is called a *trajectory*. Use 100 trajectories, 4 levels
# and `seed=2026`. Count the rows of your sample to find the number of model runs. Use
# `run_model` and pass the conversions to the Morris analyzer.
#
# Print μ (average signed effect), μ\* (average absolute effect) and σ (spread of the effects)
# for each input. Make the two Morris plots (`horizontal_bar_plot` and `covariance_plot`). See
# the Morris section of Lecture 15 for the plotting calls.
#
# Which inputs rank highest by μ\*, and which are candidates for fixing? Which have σ larger
# than μ\*, and what does that suggest about how their effects vary across the input ranges?

# %%
from SALib.sample import morris as morris_sample
from SALib.analyze import morris as morris_analyze
from SALib.plotting import morris as morris_plot

morris_X = morris_sample.sample(problem, 100, num_levels=4, seed = 67)
print('morris sample shape:', morris_X.shape)
print('morris model runs:', morris_X.shape[0])

morris_Y, morris_T = run_model(morris_X)

Si_m = morris_analyze.analyze(
    problem, morris_X, morris_Y, num_levels=4, seed=67)

print(f"{'input':10s} {'mu':>8s} {'mu*':>8s} {'sigma':>8s}")
for i, name in enumerate(problem['names']):
    print(f"{name:10s} {Si_m['mu'][i]:8.3f} {Si_m['mu_star'][i]:8.3f} {Si_m['sigma'][i]:8.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

morris_plot.horizontal_bar_plot(ax1, Si_m, {})
morris_plot.covariance_plot(ax2, Si_m, {})

plt.tight_layout()
plt.show()



# %% [markdown]
# **Answer:** T_cool, tau, T_feed, log10_A and Ea rank highest by mu, so keep those varying; W_stir, rho_cp, U, C_feed and area have mu below 0.09 and are candidates for fixing. T_cool, T_feed, tau, log10_A, Ea and area all have sigma larger than mu*, meaning their effects are non-monotone or interaction-heavy across the ranges rather than simple one-direction trends.

# %% [markdown]
# ## Task 4. Sobol indices
#
# **(a)** Sobol indices describe how much of the variation in conversion is associated with
# each input. $S_1$ measures the contribution of one input alone. $S_T$ adds that contribution
# and every interaction involving the input. $S_2$ measures the contribution of a pair beyond
# the two inputs' individual effects.
#
# Use $N = 1024$ (the base sample size), `calc_second_order=True` for both sampling and
# analysis, and `seed=2026`. Save the sample as `sobol_X` and the two model outputs as
# `sobol_Y` (conversion) and `sobol_T` (reactor temperature) for reuse. How many rows are in
# the sample? Print $S_1$ and $S_T$ for each input, largest $S_T$ first. Report the approximate
# 95% interval as $S_T$ ± `ST_conf`. SALib returns the half-width in `ST_conf`.

# %%
from SALib.analyze import sobol as sobol_analyze

N = 1024
sobol_X = sobol_sample.sample(problem, N, calc_second_order=True, seed=2026)
print('Sobol sample shape:', sobol_X.shape)

sobol_Y, sobol_T = run_model(sobol_X)

Si = sobol_analyze.analyze(
    problem, sobol_Y, calc_second_order=True, seed=2026
)

order = np.argsort(Si['ST'])[::-1]
print(f"{'input':10s} {'S1':>8s} {'ST':>8s} {'ST_conf':>10s} {'approx 95% interval':>25s}")
for i in order:
    name = problem['names'][i]
    print(f"{name:10s} {Si['S1'][i]:8.3f} {Si['ST'][i]:8.3f} "
          f"{Si['ST_conf'][i]:10.3f}   [{Si['ST'][i]-Si['ST_conf'][i]:.3f}, "
          f"{Si['ST'][i]+Si['ST_conf'][i]:.3f}]")


# %% [markdown]
# **(b)** Answer in words:
#
# 1. Rank the inputs by $S_T$. Does it agree with the Morris ranking from task 3? Morris used
#    far fewer runs: was it good enough to tell you which inputs matter?
# 2. Which input has the biggest gap between $S_T$ and $S_1$? What does that gap mean?
# 3. Compare with your local sensitivities from task 2(b). Pick the input where local and
#    global disagree most, and explain why. (Look back at your plot from task 1(b).)
# 4. Find the largest estimated second-order index above the diagonal in `Si['S2']`. Use the
#    corresponding entry in `Si['S2_conf']` as the ± half-width. Does the interval include zero?
#    What physical reason could make those two inputs interact?

# %%
S2 = Si['S2']
S2_conf = Si['S2_conf']

upper = np.triu(S2, k=1)
i2, j2 = np.unravel_index(np.nanargmax(upper), upper.shape)

print('Largest second-order index:')
print(problem['names'][i2], problem['names'][j2])
print(f"S2 = {S2[i2, j2]:.4f} ± {S2_conf[i2, j2]:.4f}")
print(f"Interval: [{S2[i2,j2]-S2_conf[i2,j2]:.4f}, {S2[i2,j2]+S2_conf[i2,j2]:.4f}]")

# %% [markdown]
# **Answer:** 
# 1)  Rank by ST: T_cool, T_feed, Ea, log10_A, tau, dH, C_feed, U, area, dS, rho_cp, W_stir. Morris got the top five right (T_cool, tau, T_feed, log10_A, Ea), so 1300 runs were enough to identify what matters. But Morris overrated dH (mu* 0.228 vs ST 0.082) and dS (0.100 vs 0.017) ; its one-at-a-time linear steps can't distinguish a real effect from one that averages out, so Sobol is needed to set final rankings.
#
# 2)  The biggest gap between ST and S1 is T_cool (0.465 vs 0.248, gap 0.217). That means most of T_cool's influence comes through interactions with other inputs, not from its own average effect. Physically, T_cool sets where on the ignition/extinction curve the reactor sits, so its effect depends strongly on the other thermal parameters (U, area, dH, T_feed) ; a signature of the maximum in the Task 1(b) plot.
#
# 3)  Local and global disagree most on T_cool. Locally S_local = +0.26 (near zero) because the base case (365 K) sits within 2 K of the conversion optimum (367 K), where ∂X/∂T_cool = 0 by definition. Globally ST = 0.465, the largest of any input, because the full 320–373 K range sweeps across the optimum and the curve rises and falls strongly. The Task 1(b) plot shows exactly this: a flat top with steep sides.
#
# 4)  The largest second-order index is dH–tau at S2 = 0.0268 ± 0.0339, and the 95% interval includes zero ; so the pair is not statistically distinguishable from zero, and this interaction is only a point estimate. The physical reason it would interact if real: dH sets heat released per mole reacted and tau sets how much reaction happens in the tank, so heat release scales with roughly dH × X(tau). With short tau little A reacts and dH barely matters; with long tau it drives the reactor up the ignition curve. That coupling is exactly what a nonzero dH–tau S2 would represent.

# %% [markdown]
# ## Task 5. Can we fix the least influential inputs?
#
# Factor fixing means holding some inputs at a constant value to reduce the number you have to
# vary. Choose the inputs with estimated $S_T < 0.03$ using the unrounded values. Fix them at
# their base values, then check how closely the predictions agree.
#
# 1. Take your Sobol sample from task 4, set the fixed columns to their base values, and run
#    the model again on the same rows. (Copy the array first: `reduced = sobol_X.copy()`.)
# 2. Plot the reduced model's conversion against the full model's, one point per row, with
#    the line $y = x$.
# 3. Use the formula below to compute the **agreement score** for the paired predictions.
#    $1 - \sum (X_\mathrm{full} - X_\mathrm{reduced})^2 / \sum (X_\mathrm{full} - \bar X_\mathrm{full})^2$.
#    The score is 1 for exact agreement and 0 if the squared error equals that of predicting
#    the full-model mean for every row. Compare it with $1 - \sum S_T$ of the inputs you fixed.
#    Treat that number as a rough check. For example, a single interaction between two fixed
#    inputs contributes to both of their total indices.
# 4. Find the largest absolute difference between the two predictions for any row. Report both
#    conversions for that row. Given the plot and this difference, when would you trust the
#    reduced model?

# %%
fixed_idx = [i for i, name in enumerate(problem['names']) if Si['ST'][i] < 0.03]
fixed_names = [problem['names'][i] for i in fixed_idx]
print('Fixed inputs:', fixed_names)

reduced = sobol_X.copy()
for i in fixed_idx:
    reduced[:, i] = base[problem['names'][i]]

X_red, T_red = run_model(reduced)
X_full = sobol_Y

plt.figure()
plt.scatter(X_full, X_red, s=5)
plt.plot([0, 1], [0, 1], 'r--')
plt.xlabel('full-model conversion')
plt.ylabel('reduced-model conversion')
plt.title('Factor fixing check')
plt.show()

score = 1.0 - np.sum((X_full - X_red)**2) / np.sum((X_full - X_full.mean())**2)
check = 1.0 - np.sum(Si['ST'][fixed_idx])
print(f'Agreement score = {score:.4f}')
print(f'1 - sum(ST_fixed) = {check:.4f}')

diff = np.abs(X_full - X_red)
k = np.argmax(diff)
print(f'Largest difference row: {k}')
print(f'X_full = {X_full[k]:.4f}')
print(f'X_reduced = {X_red[k]:.4f}')
print(f'absolute difference = {diff[k]:.4f}')

# %% [markdown]
# **Answer:**  The five inputs with ST < 0.03 (U, area, dS, rho_cp, W_stir) give an agreement score of 0.917, close to 1 − sum(ST_fixed) = 0.910, so on average the reduced model captures ~92% of the conversion variance. Row 13395 is the exception: full model X = 0.033 vs reduced X = 0.827, because fixing U and area pins the heat-removal curve so the model settles on the ignited branch while the full model stays extinguished. Trust the reduced model away from the ignition/extinction boundary; near it, the fixed inputs decide which steady state is chosen and the reduced model can be off by almost the whole range.

# %% [markdown]
# ## Task 6. What should you measure better? It depends how you run the reactor
#
# You've designed the reactor and are considering three coolant temperatures. At each setting,
# the six uncertain properties are `log10_A`, `Ea`, `dH`, `dS`, `U` and `rho_cp`. You have money
# for one set of measurements.
#
# **(a)** Make a new `problem` with those six inputs and their original ranges. Generate one
# Sobol sample with $N = 1024$ and `seed=2026`. Set `calc_second_order=False` in both sampling
# and analysis. Run the same sample at 325 K, 350 K and 373 K (the model's near-boiling limit).
# At each temperature, vary the six sampled inputs and keep the remaining inputs at their base
# values. Print a table of total Sobol indices for conversion with one row per input and one
# column per coolant temperature.
#
# Each sample row now holds only six of the model's twelve inputs. For each run start with a
# fresh `inputs = base.copy()`, then set `inputs['T_cool']` to the chosen temperature. Match
# the six names with the six values in the row, update `inputs`, and pass `**inputs` to the model.
# Keep the conversion for Sobol analysis.

# %%
uncertain_names = ['log10_A', 'Ea', 'dH', 'dS', 'U', 'rho_cp']
uncertain_idx = [problem['names'].index(name) for name in uncertain_names]

problem6 = {
    'num_vars': 6,
    'names': uncertain_names,
    'bounds': [problem['bounds'][i] for i in uncertain_idx],
}

sobol6_X = sobol_sample.sample(
    problem6, 1024, calc_second_order=False, seed=2026
)
print('Six-input Sobol sample shape:', sobol6_X.shape)

def run_model_six(sample, T_cool):
    Y = []
    for row in sample:
        inputs = base.copy()
        inputs['T_cool'] = T_cool
        for name, value in zip(uncertain_names, row):
            inputs[name] = value
        X, T = cstr_steady_state(**inputs)
        Y.append(X)
    return np.array(Y)

Si6 = {}
for Tc in [325.0, 350.0, 373.0]:
    Y6 = run_model_six(sobol6_X, Tc)
    Si6[Tc] = sobol_analyze.analyze(
        problem6, Y6, calc_second_order=False, seed=2026
    )

print(f"{'input':10s} {'325 K':>10s} {'350 K':>10s} {'373 K':>10s}")
for i, name in enumerate(uncertain_names):
    print(f"{name:10s} "
          f"{Si6[325.0]['ST'][i]:10.3f} "
          f"{Si6[350.0]['ST'][i]:10.3f} "
          f"{Si6[373.0]['ST'][i]:10.3f}")

# %% [markdown]
# **(b)** Which property would you prioritize for measurement with cold coolant? With coolant
# near boiling? Explain the change using kinetics and equilibrium. Which property would you
# give the lowest measurement priority across these three settings?

# %% [markdown]
# **Answer:**  With cold coolant (325 K) the reactor is kinetically limited, so log10_A and Ea dominate (ST ≈ 0.63–0.64) — the rate, not the equilibrium, controls conversion. Near boiling (373 K) kinetics are fast enough that equilibrium takes over, so dH becomes dominant (ST = 0.60) with dS second (0.16), because for this exothermic reaction the equilibrium conversion falls as temperature rises and how far it falls depends on dH and dS. Measure log10_A and Ea if you will run cold, dH (and secondarily dS) if you will run hot. rho_cp has the lowest ST at all three settings (0.014–0.023), so it is the lowest measurement priority.

# %% [markdown]
# **(c)** Would you run the reactor at the coolant temperature that gave the highest conversion
# in Task 1? Give two reasons for caution, including a physical effect the model leaves out.
# Use your sweep to estimate how many percentage points of conversion you'd lose by lowering
# the coolant temperature 10 K from that optimum.

# %% [markdown]
# **Answer:**    I would not run at 367 K. It is only 6 K below the 373 K boiling point, so the single-phase, constant-U assumption is nearly invalid, and the optimum sits at a maximum where small parameter errors can flip the reactor to a different steady state. Dropping the coolant 10 K costs only 1.3 percentage points of conversion (0.732 to about 0.719), a cheap margin of safety.

# %% [markdown]
# ---
#
# ### Stretch (optional)
#
# - **Scatter plots.** Plot $X$ against each input for the Sobol sample, as in class. Which
#   inputs show a clear trend? Can you see `T_cool`'s optimum?
# - **Reactor temperature.** Repeat task 4 for the reactor temperature (`sobol_T`) instead of
#   the conversion. Which inputs control the temperature, and how is that different?
# - **Convergence.** Repeat task 4(a) with $N$ = 128, 256 and 512. How much do the $S_T$ values
#   and their intervals change? What $N$ would you have been happy with?
# - **More than one steady state.** The model takes the lowest steady state when there's more than
#   one. For how many rows of your Sobol sample is there more than one? Where in the input space
#   are they? How does that help explain the largest difference you found in task 5?
