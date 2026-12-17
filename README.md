# zeocoke: zeolite catalyst effectiveness & coking deactivation

A Python tool that predicts how effective a porous (zeolite) catalyst pellet is,
and how coke formation degrades it over time, through both site poisoning and
pore blockage.

## Status
- [x] Stage 1: Thiele modulus, effectiveness factor, Weisz-Prater check
- [x] Stage 2: coke formation ODE + activity laws, catalyst lifetime
- [x] Stage 3: pore blockage coupled to diffusion (full coupled model)
- [x] Command-line tool (config file in, plots + CSV out)
- [x] Streamlit web app
- [x] Data fitting and validation

## Quick start
```
pip install numpy scipy matplotlib pytest
python -m pytest            # run the tests
python examples/stage1_demo.py
```

## Model (Stage 1)
Spherical pellet, isothermal, first-order irreversible reaction, no external
film resistance.

- Thiele modulus: phi = (R/3) sqrt(k / D_e)
- Effectiveness: eta = (1/phi)(1/tanh(3 phi) - 1/(3 phi))
- Weisz-Prater: C_WP = r_obs R^2 / (D_e C_s)

## Project layout
```
zeocoke/        model code (pure functions, no plotting)
tests/          pytest checks against hand calculations and known limits    
examples/       runnable demo scripts
data/           parameter sets from literature, each with a citation

```
# Model Limitations
-  The model assumes that coke is spread evenly through the pellet. With severe blockage, coke really only tends to pile up near the outer shell and at th epore mouths, so it can choke the pellet with even less total coke that what this model predicts. Additionally, there are two measurements that disagree when it comes to data consistency. The paper measures deactivation in two ways: 1. Coked rate constants (for example L150's rate fell to 64% of fresh), and 2. Conversion over time (94.7% -> 48.3%). These two cannot both be true under the same assumptions, so it;s fair to assume that at least one assumption is wrong. 
# Summary and final notes
- This model is subject to updates and improvements. I have used a 2012 paper titled 'Kinetics of n-Hexane Cracking over ZSM-5 Zeolites' by Konno et al as the source of data to condfigure the ZSM-5 zeolite presets. To do this I compared the tool's φ and η for each crystal size aainst the paper's table 3 to test that the Thiele modulus (φ) scales with crystal size, and that the η formula and convention match the paper's. Then I understood and coded the geometry covention (slavb vs. sphere). Both shapes use the particle's volume divided by its surface area, and so with that definition the two η curves agree when φ is a very small or very large number, and differ around the middle (0.3-3). Therefore, the convention doesn't matter for S150 and M150, which is should be noted are reaction-limited, and matters a lot for L150, which is in the transition regime: η = 0.640 as a slab vs. 0.893 as a sphere.