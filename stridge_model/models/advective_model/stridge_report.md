# Physics Simulation and STRidge Identification Report

> Numerical identification of the streamwise momentum equation from saved velocity and pressure fields.

## 1. Simulation Parameters

| Quantity | Symbol | Value | Unit |
|---|---:|---:|---|
| Fluid density | `rho` | `1.00000000e+00` | kg m$^{-3}$ |
| Dynamic viscosity | `viscosity` | `1.00000000e+02` | Pa s |
| Kinematic viscosity | `nu` | `1.00000000e+02` | m$^2$ s$^{-1}$ |
| Characteristic velocity | `u_max` | `1.00000000e-01` | m s$^{-1}$ |
| Characteristic length | `D` | `1.00000000e+00` | m |
| Reynolds number | `Re` | `1.00000000e-03` | dimensionless |
| Body force | `Fx_ext` | `0.00000000e+00` | m s$^{-2}$ |
| Grid points in x | `Nx` | `8.10000000e+01` | cells |
| Grid points in y | `Ny` | `8.10000000e+01` | cells |
| Grid spacing in x | `dx` | `1.23456790e-02` | m |
| Grid spacing in y | `dy` | `1.23456790e-02` | m |
| Time step | `dt` | `1.00000000e-07` | s |
| Numerical threshold | `epsilon` | `5.00000000e-10` | - |

## 2. Numerical Discretisation

| Quantity | Symbol | Value | Unit |
|---|---:|---:|---|
| Parameters listed above are the values used by the selected solver. |  |  |  |

## 3. Data and Pre-processing

| Quantity | Value |
|---|---:|
| Loaded field shape $(t, x, y)$ | `[(446, 81, 81)]` |
| Regression field shape $(t, x, y)$ | `[(50, 77, 77)]` |
| Regression samples | `296,450` |
| Dictionary terms | `5` |
| First saved time index | `1` |
| Temporal crop at each boundary | `500` layers |
| x-boundary crop | `2` points |
| y-boundary crop | `2` points |

## 4. Governing Equation Verification

### Reference equation

`u_t =- 1.00000000e+00*uu_x - 1.00000000e+00*vu_y + 1.00000000e+02*u_xx + 1.00000000e+02*u_yy - 1.00000000e+00*p_x`

### Learned equation

`u_t =- 7.11585865e+01*uu_x + 2.31985503e+01*vu_y + 9.64722737e+01*u_xx + 1.02952786e+02*u_yy - 1.14806541e+00*p_x`

| Term | Reference coefficient | Learned coefficient | Percentage error |
|---|---:|---:|---:|
| `uu_x` | `-1.00000000e+00` | `-7.11585865e+01` | `7.01585865e+03%` |
| `vu_y` | `-1.00000000e+00` | `+2.31985503e+01` | `2.41985503e+03%` |
| `u_xx` | `+1.00000000e+02` | `+9.64722737e+01` | `3.52772631e+00%` |
| `u_yy` | `+1.00000000e+02` | `+1.02952786e+02` | `2.95278614e+00%` |
| `p_x` | `-1.00000000e+00` | `-1.14806541e+00` | `1.48065408e+01%` |

## 5. STRidge Selection and Error Metrics

| Metric | Value |
|---|---:|
| Regularisation parameter, $\lambda$ | `1.00000000e-06` |
| Selected tolerance | `1.00000000e-01` |
| L0 penalty | `5.00000000e+00` |
| Training RMSE | `3.05489263e+01` |
| Validation RMSE | `3.07907486e+01` |

## 6. Reproducibility Notes

- Input directory: `/Users/minnie/Desktop/PhysicsFYP/ns_solver/stridge_model/models/advective_model/output_stokes_npz/fourmovingwalls_Nx81/run_001`
- Fields were loaded starting at saved time index `1`.
- Derivatives were calculated using second-order edge-aware finite differences via `numpy.gradient`.
- The learned equation is compared term-by-term with the supplied reference coefficients.

## 7. Transverse Momentum Equation

### Reference equation

`v_t =- 1.00000000e+00*uv_x - 1.00000000e+00*vv_y + 1.00000000e+02*v_xx + 1.00000000e+02*v_yy - 1.00000000e+00*p_y`

### Learned equation

`v_t =3.39064500e+01*uv_x - 3.80386816e+00*vv_y + 1.02909641e+02*v_xx + 9.64323878e+01*v_yy - 1.14685598e+00*p_y`

| Term | Reference coefficient | Learned coefficient | Percentage error |
|---|---:|---:|---:|
| `uv_x` | `-1.00000000e+00` | `+3.39064500e+01` | `3.49064500e+03%` |
| `vv_y` | `-1.00000000e+00` | `-3.80386816e+00` | `2.80386816e+02%` |
| `v_xx` | `+1.00000000e+02` | `+1.02909641e+02` | `2.90964089e+00%` |
| `v_yy` | `+1.00000000e+02` | `+9.64323878e+01` | `3.56761222e+00%` |
| `p_y` | `-1.00000000e+00` | `-1.14685598e+00` | `1.46855980e+01%` |

### V STRidge Selection and Error Metrics

| Metric | Value |
|---|---:|
| Selected tolerance | `1.00000000e-01` |
| Training RMSE | `3.03920058e+01` |
| Validation RMSE | `3.14068902e+01` |
