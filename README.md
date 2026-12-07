# zeocoke: zeolite catalyst effectiveness & coking deactivation

A Python tool that predicts how effective a porous (zeolite) catalyst pellet is,
and how coke formation degrades it over time, through both site poisoning and
pore blockage.

## Status
- [x] Stage 1: Thiele modulus, effectiveness factor, Weisz-Prater check
- [x] Stage 2: coke formation ODE + activity laws, catalyst lifetime
- [x] Stage 3: pore blockage coupled to diffusion (full coupled model)
- [ ] Command-line tool (config file in, plots + CSV out)
- [ ] Streamlit web app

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
-  The model assumes that coke is spread evenly through the pellet. With severe blockage, coke really only tends to pile up near the outer shell and at th epore mouths, so it can choke the pellet with even less total coke that what this model predicts.