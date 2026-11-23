"""
    saturation_adjustment(s, xi, mu, mu_l, tol)

Iteratively adjust the vapor and liquid water mixing ratios to achieve thermodynamic
equilibrium at saturation using a Newton-Raphson method at constant pressure.

# Arguments
- `s`: Entropy variable
- `xi`: Mass variable (related to dry air density)
- `mu`: Total water variable (transformed mixing ratio)
- `mu_l`: Liquid water variable (transformed mixing ratio)
- `tol`: Convergence tolerance for the supersaturation residual [kg/kg]

# Returns
- `(dq, dT)`: Tuple of the change in vapor mixing ratio [kg/kg] and temperature adjustment [K]
"""
function saturation_adjustment(s, xi, mu, mu_l, tol)

    incr = 1.0e-6
    local q_v, rho_d, Tk, p = thermodynamic_tuple(s, xi, mu)

    # Check to see if evaporation or condensation are possible
    if q_v == 0.0
        # No water in this simulation
        return (0.0, 0.0)
    end

    local q_l = inv_mu_transform(mu_l)               # Liquid mixing ratio
    local q_sat = q_sat_liquid(Tk, p)
    iterations = 1
    e_s = sat_pressure_liquid_buck(Tk, p)
    dqsdT = sat_pressure_liquid_buck_dT(Tk,p) * Eps * p / (p - e_s)^2
    dq = (q_sat - q_v)/(1.0 + (L_v(Tk) * dqsdT /(Cpd + ((q_v) * Cpv) + ((q_l) * Cl))))
    SS = q_v - q_sat

    # If dq < tol (default eps) then it is numerically saturated
    if abs(SS) < tol
        return (0.0, 0.0)
    end

    # Initial guess for dT based on constant pressure
    dT = -dq * L_v(Tk) / (Cpd + ((q_v) * Cpv) + ((q_l) * Cl))
    while abs(SS) > tol && iterations < 10

        dq_up = dq + incr
        dT = -dq_up * L_v(Tk) / (Cpd + ((q_v) * Cpv) + ((q_l) * Cl))
        new_q_v = q_v + dq_up
        new_q_sat = q_sat_liquid(Tk + dT, p)
        SS_up = new_q_v - new_q_sat

        dT = -dq * L_v(Tk) / (Cpd + ((q_v) * Cpv) + ((q_l) * Cl))
        new_q_v = q_v + dq
        new_q_sat = q_sat_liquid(Tk + dT, p)
        SS = SS_down = new_q_v - new_q_sat
        dSSdq = (SS_up - SS_down) / incr
        if abs(dSSdq) > 0
            dq = dq - (SS/dSSdq)
        else
            break
        end
        #println("$iterations: $new_q_v, $new_q_sat, $dT, $SS = $dq")
        iterations += 1
    end

    # Adjust to ensure no negative water
    q_test = q_v + dq
    if q_test < 0.0
        dq = -q_v
        dT = -dq * L_v(Tk) / (Cpd + ((q_v) * Cpv) + ((q_l) * Cl))
        #println("No water left to condense")
    end
    q_test = q_l - dq
    if q_test < 0.0
        dq = q_l
        dT = -dq * L_v(Tk) / (Cpd + ((q_v) * Cpv) + ((q_l) * Cl))
        #println("Evaporated all the water")
    end

    return (dq, dT)
end

"""
    linear_saturation_adjustment(qss, Tk, p, q_v, q_l)

Compute a linearized saturation adjustment for the vapor mixing ratio, accounting for
the dependence of saturation on temperature via the `Q_s` factor.

# Arguments
- `qss`: Supersaturation mixing ratio (q_v - q_sat) [kg/kg]
- `Tk`: Temperature [K]
- `p`: Pressure [hPa]
- `q_v`: Water vapor mixing ratio [kg/kg]
- `q_l`: Liquid water mixing ratio [kg/kg]

# Returns
- `dq`: Change in vapor mixing ratio due to condensation or evaporation [kg/kg]
"""
function linear_saturation_adjustment(qss, Tk, p, q_v, q_l)

    # Check to see if evaporation or condensation are possible
    if q_v == 0.0
        # No water in this simulation
        return 0.0
    end

    q_sat = q_sat_liquid(Tk, p)
    Q_s = Q_s_factor(Tk, p, q_v, q_l)
    dq = (q_v - q_sat - qss)/(1.0 + Q_s)

    # Adjust to ensure no negative water
    dq = min(q_v, dq)
    dq = max(-q_l, dq)
    return dq
end

"""
    q_condensation_qss(qss, Tk, p, rho_d, q_v, q_c, q_r, N_c)

Compute the condensation rate scaled by the condensation timescale, using the
supersaturation mixing ratio and cloud droplet properties.

# Arguments
- `qss`: Supersaturation mixing ratio (q_v - q_sat) [kg/kg]
- `Tk`: Temperature [K]
- `p`: Pressure [hPa]
- `rho_d`: Dry air density [kg/m³]
- `q_v`: Water vapor mixing ratio [kg/kg]
- `q_c`: Cloud water mixing ratio [kg/kg]
- `q_r`: Rain water mixing ratio [kg/kg]
- `N_c`: Cloud droplet number concentration [#/cm³]

# Returns
- `q_cond`: Condensation rate scaled by the inverse condensation timescale [kg/kg/s]

# References
- Ooyama (2001)
"""
function q_condensation_qss(qss, Tk, p, rho_d, q_v, q_c, q_r, N_c)

    q_l = q_c + q_r
    Q_s = Q_s_factor(Tk, p, q_v, q_l)
    cloudtau = 0.0
    if qss >= 0.0
        # Saturated so can condense water
        r_c = cloud_droplet_radius.(N_c, q_c, rho_d)
        cloudtau = invtau_condensation(Tk, p, N_c, r_c)
    else
        if q_c > 1.0e-8
            # Unsaturated with liquid water to evaporate
            r_c = cloud_droplet_radius.(N_c, q_c, rho_d)
            cloudtau = invtau_condensation(Tk, p, N_c, r_c)
        end
    end
    q_cond = qss/(1.0 + Q_s)
    # Adjust to ensure no negative water
    q_cond = min(q_v, q_cond)
    q_cond = max(-q_c, q_cond)
    q_cond = q_cond * cloudtau
    return q_cond #, cloudtau
end

"""
    q_condensation_relaxation(qss, Tk, p, q_v, q_l, N_c, r_c)

Compute the condensation or evaporation rate from an advected supersaturation
mixing ratio using a fixed-droplet-property relaxation timescale. This is the
scheme used by the restored `BF02_test` equation set and matches the formulation
that passed the Bryan & Fritsch (2002) moist benchmark (commit a4bf2a0).

# Arguments
- `qss`: Supersaturation mixing ratio (q_v - q_sat) [kg/kg]
- `Tk`: Temperature [K]
- `p`: Pressure [hPa]
- `q_v`: Water vapor mixing ratio [kg/kg]
- `q_l`: Liquid water mixing ratio [kg/kg]
- `N_c`: Cloud droplet number concentration [#/cm³]
- `r_c`: Cloud droplet radius [microns]

# Returns
- `q_cond`: Condensation rate scaled by the inverse condensation timescale [kg/kg/s]

# References
- Ooyama (2001); Bryan & Fritsch (2002)
"""
function q_condensation_relaxation(qss, Tk, p, q_v, q_l, N_c, r_c)

    Q_s = Q_s_factor(Tk, p, q_v, q_l)
    q_cond = qss/(1.0 + Q_s)
    # Adjust to ensure no negative water
    q_cond = min(q_v, q_cond)
    q_cond = max(-q_l, q_cond)
    invtau = invtau_condensation(Tk, p, N_c, r_c)
    return q_cond*invtau
end

"""
    q_condensation(sat_ratio, Tk, p, rho_d, q_v, q_c, max_N_c)

Compute the condensation or evaporation rate for cloud droplets using explicit
droplet growth physics, including nucleation via a Twomey-type activation and
a minimum droplet radius threshold.

# Arguments
- `sat_ratio`: Saturation ratio (q_v / q_sat) [dimensionless]
- `Tk`: Temperature [K]
- `p`: Pressure [hPa]
- `rho_d`: Dry air density [kg/m³]
- `q_v`: Water vapor mixing ratio [kg/kg]
- `q_c`: Cloud water mixing ratio [kg/kg]
- `max_N_c`: Maximum cloud droplet number concentration [#/cm³]

# Returns
- `q_cond`: Condensation rate [kg/kg/s]

# References
- Ooyama (2001)
"""
function q_condensation(sat_ratio, Tk, p, rho_d, q_v, q_c, max_N_c)

    q_cond = 0.0
    # N_c in #/cm^3, r_c in microns, which cancel out the units in the calculation
    N_c = max_N_c
    r_c = cloud_droplet_radius.(N_c, q_c, rho_d)
    if q_c > 1.0e-8
        if sat_ratio < 1.0
            # Evaporation is possible
            if r_c < 1.0
                # Get the number of 1 micron cloud droplets
                r_c = 1.0 # Set a minimum radius
                N_c = cloud_droplet_number(r_c, q_c, rho_d)
                if N_c < 1.0
                    # Not enough cloud droplets to evaporate
                    N_c = 0.0
                end
            else
                # Fully activated
                N_c = max_N_c
            end
        end
    elseif sat_ratio > 1.0001
        # Check for nucleation
        if r_c < 1.0
            # No cloud droplets, so set to 1 micron
            r_c = 1.0
            # Linear interpolation of Twomey relationship
            N_c = min(1.0e4 * N_c * (sat_ratio - 1.0), max_N_c)
        end
    end
    if N_c > 0.0 && r_c > 0.0
        # Calculate the condensation rate
        G = droplet_growth_rate(Tk, p)
        q_cond = 4.0 * pi * rho_l * G * (sat_ratio - 1.0) * N_c * r_c
    end

    # Adjust to ensure no negative water
    q_cond = min(q_v, q_cond)
    q_cond = max(-q_c, q_cond)
    return q_cond
end

"""
    q_evaporation(sat_ratio, Tk, p, rho_d, q_v, q_r, mean_r)

Compute the evaporation rate of rain drops using explicit droplet growth physics.
Evaporation occurs only when the environment is subsaturated and rain water is present.

# Arguments
- `sat_ratio`: Saturation ratio (q_v / q_sat) [dimensionless]
- `Tk`: Temperature [K]
- `p`: Pressure [hPa]
- `rho_d`: Dry air density [kg/m³]
- `q_v`: Water vapor mixing ratio [kg/kg]
- `q_r`: Rain water mixing ratio [kg/kg]
- `mean_r`: Mean radius of rain drops [μm]

# Returns
- `q_evap`: Evaporation rate (positive definite, vapor source) [kg/kg/s]

# References
- Ooyama (2001)
"""
function q_evaporation(sat_ratio, Tk, p, rho_d, q_v, q_r, mean_r)

    q_evap = 0.0
    # N_r in #/cm^3, r_r in microns, which cancel out the units in the calculation
    if q_r > 1.0e-8 && sat_ratio < 1.0
        # Evaporation is possible
        r_r = mean_r # Mean radius of the rain drops in microns
        N_r = cloud_droplet_number(r_r, q_r, rho_d)
        if N_r > 0.0 && r_r > 0.0
            # Calculate the evaporation rate
            G = droplet_growth_rate(Tk, p)
            q_evap = -4.0 * pi * rho_l * G * (sat_ratio - 1.0) * N_r * r_r
           # Adjust to ensure no negative water
            q_evap = min(q_r, q_evap)
        end
    end

    return q_evap
end

"""
    s_condensation(q_cond, Tk, rho_d, q_v, q_l, p)

Compute the entropy source/sink due to condensation or evaporation of cloud water.
The entropy change accounts for latent heating, liquid heat capacity, and vapor
pressure contributions.

# Arguments
- `q_cond`: Condensation rate (positive for condensation, negative for evaporation) [kg/kg/s]
- `Tk`: Temperature [K]
- `rho_d`: Dry air density [kg/m³]
- `q_v`: Water vapor mixing ratio [kg/kg]
- `q_l`: Total liquid water mixing ratio [kg/kg]
- `p`: Pressure [hPa]

# Returns
- `ds`: Entropy tendency due to condensation [J/(kg·K·s)]
"""
function s_condensation(q_cond, Tk, rho_d, q_v, q_l, p)

    Cm = (q_l * Cl)/(Cvd + (q_v * Cvv) + (q_l * Cl))
    e = vapor_pressure(p, q_v)
    sat_e = sat_pressure_liquid_buck(Tk, p)
    RH = e / sat_e
    if RH <= 0.0
        RH = 1.0e-6
    end
    ds = q_cond * ( ((-L_v(Tk)* Cm)/Tk) -(Cl * log(Tk / T_0)) )#+ (Rv*(log(RH)) ))
    return ds
end

"""
    s_condensation(q_evap, q_cond, Tk, rho_d, q_v, q_l, p)

Compute the entropy source/sink due to the net effect of condensation and evaporation.
This method accepts separate condensation and evaporation rates and computes the
entropy change from their difference.

# Arguments
- `q_evap`: Evaporation rate (positive definite) [kg/kg/s]
- `q_cond`: Condensation rate (positive for condensation) [kg/kg/s]
- `Tk`: Temperature [K]
- `rho_d`: Dry air density [kg/m³]
- `q_v`: Water vapor mixing ratio [kg/kg]
- `q_l`: Total liquid water mixing ratio [kg/kg]
- `p`: Pressure [hPa]

# Returns
- `ds`: Entropy tendency due to net phase change [J/(kg·K·s)]
"""
function s_condensation(q_evap, q_cond, Tk, rho_d, q_v, q_l, p)

    Cm = (q_l * Cl)/(Cvd + (q_v * Cvv) + (q_l * Cl))
    e = vapor_pressure(p, q_v)
    sat_e = sat_pressure_liquid_buck(Tk, p)
    RH = e / sat_e
    if RH <= 0.0
        RH = 1.0e-6
    end
    ds = (q_cond - q_evap) * ( ((-L_v(Tk)* Cm)/Tk) -(Cl * log(Tk / T_0)) )# + (Rv*(log(RH))) )
    return ds
end

"""
    s_condensation_relaxation(q_cond, Tk, rho_d, q_v, q_l, p)

Compute the entropy source/sink due to condensation for the restored `BF02_test`
qss-relaxation scheme. Matches the formulation that passed the Bryan & Fritsch
(2002) moist benchmark (commit a4bf2a0); differs from [`s_condensation`](@ref)
by the absence of the `+Rv` vapor entropy term added later for the primitive
equation set.

# Arguments
- `q_cond`: Condensation rate (positive for condensation) [kg/kg/s]
- `Tk`: Temperature [K]
- `rho_d`: Dry air density [kg/m³]
- `q_v`: Water vapor mixing ratio [kg/kg]
- `q_l`: Total liquid water mixing ratio [kg/kg]
- `p`: Pressure [hPa]

# Returns
- `ds`: Entropy tendency due to condensation [J/(kg·K·s)]
"""
function s_condensation_relaxation(q_cond, Tk, rho_d, q_v, q_l, p)

    if q_cond == 0.0
        # Avoid 0 * log(0) = NaN when there is no vapor and no condensation
        return 0.0
    end
    Cm = (q_l * Cl)/(Cvd + (q_v * Cvv) + (q_l * Cl))
    e = vapor_pressure(p, q_v)
    sat_e = sat_pressure_liquid_buck(Tk, p)
    # The Rv*log(e/sat_e) = R_v*ln(H) term is the irreversible entropy PRODUCTION of
    # phase change away from saturation (T ds_irr = -R_v T ln(H) dq_v >= 0) and belongs
    # in the entropy source: total entropy is NOT conserved under finite-supersaturation
    # condensation, while total energy is (see reference/Scythe_moist_compressible.tex,
    # entropy budget). It was removed during the sigma-set experiments, which changed
    # the moist base-state/bubble construction and weakened the BF02 thermal.
    ds = q_cond * ( ((-L_v(Tk)* Cm)/Tk) -(Cl * log(Tk / T_0)) + (Rv*log(e/sat_e)) )
    return ds
end

"""
    s_vapor_mixing(q_flux, Tk, rho_d, q_v)

Compute the entropy change due to external addition or removal of water vapor
without phase change (e.g., turbulent mixing or surface fluxes). The heating terms
are zero, so only the vapor entropy contribution remains.

# Arguments
- `q_flux`: Rate of vapor mixing ratio change from external sources [kg/kg/s]
- `Tk`: Temperature [K]
- `rho_d`: Dry air density [kg/m³]
- `q_v`: Water vapor mixing ratio [kg/kg]

# Returns
- `ds`: Entropy tendency due to vapor mixing [J/(kg·K·s)]
"""
function s_vapor_mixing(q_flux, Tk, rho_d, q_v)

    # If vapor is mixed or externally added or removed without condensation
    # then the heating terms are zero and this is the entropy change
    ds = q_flux * ( vapor_entropy(Tk, rho_d, q_v) - Rv )
    return ds
end

"""
    Q_s_factor(Tk, p, q_v, q_l)

Compute the thermodynamic factor Q_s that accounts for the temperature dependence
of the saturation mixing ratio in the linearized condensation equation. This factor
appears in the denominator of the saturation adjustment (1 + Q_s).

# Arguments
- `Tk`: Temperature [K]
- `p`: Pressure [hPa]
- `q_v`: Water vapor mixing ratio [kg/kg]
- `q_l`: Liquid water mixing ratio [kg/kg]

# Returns
- `Q_s`: Dimensionless thermodynamic factor [dimensionless]
"""
function Q_s_factor(Tk, p, q_v, q_l)

    q_sat = q_sat_liquid(Tk, p)
    e_s = sat_pressure_liquid_buck(Tk, p)
    dqsdT = sat_pressure_liquid_buck_dT(Tk,p) * Eps * p / (p - e_s)^2
    Q_s = L_v(Tk) * dqsdT /(Cpd + ((q_v) * Cpv) + ((q_l) * Cl))
end

"""
    dqsdp(Tk, p, rho_d, q_v, q_l)

Compute the derivative of the saturation mixing ratio with respect to pressure,
accounting for both the direct pressure dependence and the indirect effect through
temperature changes at constant entropy.

# Arguments
- `Tk`: Temperature [K]
- `p`: Pressure [hPa]
- `rho_d`: Dry air density [kg/m³]
- `q_v`: Water vapor mixing ratio [kg/kg]
- `q_l`: Liquid water mixing ratio [kg/kg]

# Returns
- `dqsdp`: Pressure derivative of saturation mixing ratio [kg/kg/hPa]
"""
function dqsdp(Tk, p, rho_d, q_v, q_l)

    q_sat = q_sat_liquid(Tk, p)
    e_s = sat_pressure_liquid_buck(Tk, p)
    dqsdT = sat_pressure_liquid_buck_dT(Tk,p) * Eps * p / (p - e_s)^2
    dqsdp = (q_sat/(100.0*(p-e_s)) - (dqsdT /(rho_d*(Cpd + ((q_v) * Cpv) + ((q_l) * Cl)))))
    return dqsdp
end

"""
    invtau_condensation(Tk, p, N_c, r_c)

Compute the inverse condensation timescale (1/τ) based on vapor diffusivity and
cloud droplet properties. A larger value indicates faster relaxation toward saturation.

# Arguments
- `Tk`: Temperature [K]
- `p`: Pressure [hPa]
- `N_c`: Cloud droplet number concentration [#/cm³]
- `r_c`: Cloud droplet radius [μm]

# Returns
- `invtau`: Inverse condensation timescale [1/s]
"""
function invtau_condensation(Tk, p, N_c, r_c)

    Dv = vapor_diffusivity(Tk, p)
    # Nc in #/cm^3, r_c in microns
    invtau = 4 * pi * Dv * N_c * (r_c*1.0e-4)
    return invtau
end

"""
    cloud_droplet_radius(N_c, q_c, rho_d)

Compute the mean cloud droplet radius assuming a monodisperse distribution of
spherical liquid water droplets.

# Arguments
- `N_c`: Cloud droplet number concentration [#/cm³]
- `q_c`: Cloud water mixing ratio [kg/kg]
- `rho_d`: Dry air density [kg/m³]

# Returns
- `r_c`: Mean cloud droplet radius [μm]
"""
function cloud_droplet_radius(N_c, q_c, rho_d)

    # Nc in #/cm^3, r_c in microns
    rho_c = q_c * rho_d # kg/m^3
    # Mass per cloud droplet
    kg_drop = rho_c / (N_c * 1.0e6)
    r_c = 1.0e6 * (kg_drop * 3.0 / (4000.0 * pi))^(1.0/3.0)
    # Set a minimum radius
    #if r_c < 10.0
    #    r_c = 10.0
    #end
    return r_c
end

"""
    cloud_droplet_number(r_c, q_c, rho_d)

Compute the cloud droplet number concentration given a known droplet radius and
cloud water content, assuming a monodisperse distribution of spherical droplets.
This is the inverse of [`cloud_droplet_radius`](@ref).

# Arguments
- `r_c`: Cloud droplet radius [μm]
- `q_c`: Cloud water mixing ratio [kg/kg]
- `rho_d`: Dry air density [kg/m³]

# Returns
- `N_c`: Cloud droplet number concentration [#/cm³]
"""
function cloud_droplet_number(r_c, q_c, rho_d)

    if r_c == 0.0
        return 0.0
    end
    # Nc in #/cm^3, r_c in microns
    rho_c = q_c * rho_d # kg/m^3
    # Mass per cloud droplet
    kg_drop = 4.0 * pi * (r_c * 1.0e-6)^3 * rho_l / 3.0 # kg
    N_c = rho_c / kg_drop # #/m^3
    return N_c * 1.0e-6 # Convert to #/cm^3
end

"""
    vapor_diffusivity(Tk, p)

Compute the diffusivity of water vapor in air as a function of temperature and pressure.

# Arguments
- `Tk`: Temperature [K]
- `p`: Pressure [hPa]

# Returns
- `Dv`: Vapor diffusivity [cm²/s]

# References
- Pruppacher & Klett (1997)
"""
function vapor_diffusivity(Tk, p)

    # From Pruppacher and Klett, 1997
    # Tk in K, p in hPa
    # Dv in cm^2/s
    return 0.211 * (Tk/273.15)^1.94 * (1013.25/p)
end

"""
    condensation_adjustment(mtile, colstart, colend, t)

Perform a saturation adjustment on the model tile columns, updating entropy (`s`),
total water (`mu`), and cloud water (`mu_c`) in place. Uses an explicit Euler method
with a relaxation timescale factor of 0.25. The supersaturation is diagnosed from
an advected saturation ratio variable.

# Arguments
- `mtile::ModelTile`: Model tile containing prognostic and reference state variables
- `colstart::Int64`: Starting index of the column range to adjust
- `colend::Int64`: Ending index of the column range to adjust
- `t::Int64`: Current time step index
"""
function condensation_adjustment(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    # Calculate the condensation rate from the advected variables
    s_index = mtile.model.grid_params.vars["s"]
    s = view(mtile.var_np1,colstart:colend,s_index)

    # Xi is not modified
    xi_index = mtile.model.grid_params.vars["xi"]
    xi = view(mtile.var_np1,colstart:colend,xi_index)

    mu_index = mtile.model.grid_params.vars["mu"]
    mu = view(mtile.var_np1,colstart:colend,mu_index)

    mu_c_index = mtile.model.grid_params.vars["mu_c"]
    mu_c = view(mtile.var_np1,colstart:colend,mu_c_index)

    mu_r_index = mtile.model.grid_params.vars["mu_r"]
    mu_r = view(mtile.var_np1,colstart:colend,mu_r_index)

    sat_ratio_index = mtile.model.grid_params.vars["sat_ratio"]
    sat_ratio = view(mtile.var_np1,colstart:colend,sat_ratio_index)
    #sat_ratio = inv_mu_transform.(mu_sat)
    #sat_ratio = max.(sat_ratio, 1.0e-6)

    # Get reference state
    s_total = s .+ ref_entropy(mtile.ref_state)[:,1]
    xi_total = xi .+ ref_xi(mtile.ref_state)[:,1]
    mubar = ref_mu(mtile.ref_state)[:,1]
    mu_total = mu .+ mubar
    satbar = ref_sat(mtile.ref_state)[:,1]

    thermo = thermodynamic_tuple.(s_total, xi_total, mu_total)
    q_v = [x[1] for x in thermo]    # Total water vapor mixing ratio
    rho_d = [x[2] for x in thermo]  # Dry air density
    Tk = [x[3] for x in thermo]     # Temperature in K
    p = [x[4] for x in thermo]      # Total air pressure
    q_c_total = inv_mu_transform.(mu_c) # Cloud mixing ratio
    q_c = q_c_total #.- q_v # Condensate mixing ratio
    mu_c_factor = dmudq.(mu_c, q_c_total)
    q_c[q_c .<= 1.0e-12] .= 0.0       # 4.1e-9 is a threshold for 1 micron drop per cm^3 at 1 kg/m^3
    q_r_total = inv_mu_transform.(mu_r) # Rain mixing ratio
    q_r = q_r_total #.- q_c_total # Precipitation mixing ratio
    q_r[q_r .<= 1.0e-12] .= 0.0
    q_l = q_c .+ q_r                # Liquid mixing ratio
    q_sat = q_sat_liquid.(Tk, p)
    Q_s = Q_s_factor.(Tk, p, q_v, q_l)

    #sat_ratio = inv_mu_transform.(sat_prime .+ satbar) # Saturation ratio
    q_sat = q_sat_liquid.(Tk, p)
    #sat_ratio = q_v ./ q_sat # Saturation ratio
    sat_ratio_adj = sat_ratio #max.(sat_ratio, 1.0e-6)
    qss = (q_sat .* sat_ratio_adj) .- q_sat # qss / q_sat = (q_v .- q_sat)/q_sat

    # Do the increment using explicit Euler integration
    tau_r = 0.25
    q_cond = (q_v .- q_sat .- qss) ./ (1.0 .+ Q_s)
    for i in 1:length(q_cond)
        if qss[i] < 0.0
            # Restrict spurious condensation if qss is negative
            if q_cond[i] > 0.0
                q_cond[i] = 0.0
            else
                # Restrict adjustment to available condensate
                q_cond[i] = max(-q_c[i], q_cond[i])
            end
        else
            # Restrict condensation to available water vapor
            q_cond[i] = min(q_v[i], q_cond[i])
        end
    end

    mu .= @. mu - tau_r * dmudq(mu_total, q_v) * q_cond
    mu_c .= @. mu_c + tau_r * dmudq(mu_c, q_c_total) * q_cond
    s .= @. s + tau_r * s_condensation(q_cond, Tk, rho_d, q_v, q_l, p)

    # Adjust the condensate and precipitation mixing ratios
    #mu_c_adjust = mu_transform.(q_c .+ q_v) .- ref_mu(mtile.ref_state)[:,1]
    #mu_c .= @. mu_c + tau_r * (mu_c_adjust - mu_c)

    #mu_r_adjust = mu_transform.(q_r .+ q_c .+ q_v) .- ref_mu(mtile.ref_state)[:,1]
    #mu_r .= @. mu_r + tau_r * (mu_r_adjust - mu_r)

    # Incorrect implicit method
    #dq = @. tau_r * ( ((2.0 * Q_s - 1.0) * q_v) - (0.75 * Q_s * qv_n) + q_sat + qss) / (1.0 + (1.25 * Q_s * tau_r))

end

"""
    condensation_adjustment_qss(mtile, colstart, colend, t)

Perform a saturation adjustment for the restored `BF02_test` equation set, which
carries liquid water in `mu_l` and an advected supersaturation mixing ratio in
`qss`. Updates entropy (`s`), water vapor (`mu`), and liquid water (`mu_l`) in
place using an explicit Euler increment with a relaxation factor of 0.25.

Restored from the formulation that passed the Bryan & Fritsch (2002) moist
benchmark (commit a4bf2a0), with two deliberate changes: the reference liquid
water profile (`mu_lbar`) is zero since `ReferenceState` no longer carries it,
and the condensation limiters are applied elementwise (the original applied
`min`/`max` to whole arrays, which compares lexicographically and was a no-op
in practice).

# Arguments
- `mtile::ModelTile`: Model tile containing prognostic and reference state variables
- `colstart::Int64`: Starting index of the column range to adjust
- `colend::Int64`: Ending index of the column range to adjust
- `t::Int64`: Current time step index
"""
function condensation_adjustment_qss(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    # Calculate the condensation rate from the advected variables
    s_index = mtile.model.grid_params.vars["s"]
    s = view(mtile.var_np1,colstart:colend,s_index)

    # Xi is not modified
    xi_index = mtile.model.grid_params.vars["xi"]
    xi = view(mtile.var_np1,colstart:colend,xi_index)

    mu_index = mtile.model.grid_params.vars["mu"]
    mu = view(mtile.var_np1,colstart:colend,mu_index)

    mu_l_index = mtile.model.grid_params.vars["mu_l"]
    mu_l = view(mtile.var_np1,colstart:colend,mu_l_index)

    qss_index = mtile.model.grid_params.vars["qss"]
    qss = view(mtile.var_np1,colstart:colend,qss_index)

    # Get total state from the reference profile. The reference liquid water
    # is zero, so mu_l is the full liquid water variable.
    s_total = s .+ ref_entropy(mtile.ref_state)[:,1]
    xi_total = xi .+ ref_xi(mtile.ref_state)[:,1]
    mu_total = mu .+ ref_mu(mtile.ref_state)[:,1]

    thermo = thermodynamic_tuple.(s_total, xi_total, mu_total)
    q_v = [x[1] for x in thermo]    # Total water vapor mixing ratio
    rho_d = [x[2] for x in thermo]  # Dry air density
    Tk = [x[3] for x in thermo]     # Temperature in K
    p = [x[4] for x in thermo]      # Total air pressure
    q_l = inv_mu_transform.(mu_l)   # Liquid mixing ratio
    q_sat = q_sat_liquid.(Tk, p)
    Q_s = Q_s_factor.(Tk, p, q_v, q_l)

    # Do the increment using explicit Euler integration
    tau_r = 0.25
    q_cond = (q_v .- q_sat .- qss) ./ (1.0 .+ Q_s)
    # Restrict condensation to available vapor and evaporation to available liquid
    q_cond = min.(q_v, q_cond)
    q_cond = max.(-q_l, q_cond)

    mu .= @. mu - tau_r * dmudq(mu_total, q_v) * q_cond
    mu_l .= @. mu_l + tau_r * dmudq(mu_l, q_l) * q_cond
    s .= @. s + tau_r * s_condensation_relaxation(q_cond, Tk, rho_d, q_v, q_l, p)

end

"""
    condensation_adjustment_BF02(mtile, colstart, colend, t)

Perform a saturation adjustment using the Bryan & Fritsch (2002) approach, updating
entropy (`s`), total water (`mu`), and cloud water (`mu_c`) in place. The supersaturation
is diagnosed directly from the thermodynamic state (q_v - q_sat) rather than an
advected saturation variable. Uses untransformed q_v stored in implicit forcing arrays.

# Arguments
- `mtile::ModelTile`: Model tile containing prognostic and reference state variables
- `colstart::Int64`: Starting index of the column range to adjust
- `colend::Int64`: Ending index of the column range to adjust
- `t::Int64`: Current time step index
"""
function condensation_adjustment_BF02(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    # Calculate the condensation rate from the advected variables
    s_index = mtile.model.grid_params.vars["s"]
    s = view(mtile.var_np1,colstart:colend,s_index)

    # Xi is not modified
    xi_index = mtile.model.grid_params.vars["xi"]
    xi = view(mtile.var_np1,colstart:colend,xi_index)

    mu_index = mtile.model.grid_params.vars["mu"]
    mu = view(mtile.var_np1,colstart:colend,mu_index)
    # Using mu implicit as placeholder for untransformed q_v
    qv_n = view(mtile.impdot_n,colstart:colend,mu_index)
    qv_nm1 = view(mtile.impdot_nm1,colstart:colend,mu_index)

    mu_c_index = mtile.model.grid_params.vars["mu_c"]
    mu_c = view(mtile.var_np1,colstart:colend,mu_c_index)

    #mu_r_index = mtile.model.grid_params.vars["mu_r"]
    #mu_r = view(mtile.var_np1,colstart:colend,mu_r_index)

    mu_sat_index = mtile.model.grid_params.vars["mu_sat"]
    mu_sat = view(mtile.var_np1,colstart:colend,mu_sat_index)
    sat_ratio = inv_mu_transform.(mu_sat)
    sat_ratio = max.(sat_ratio, 1.0e-6)

    # Store absolute qss in implicit forcing
    qss = view(mtile.impdot_n,colstart:colend,mu_sat_index)
    qss_nm1 = view(mtile.impdot_nm1,colstart:colend,mu_sat_index)

    # Get reference state
    s_total = s .+ ref_entropy(mtile.ref_state)[:,1]
    xi_total = xi .+ ref_xi(mtile.ref_state)[:,1]
    mu_total = mu .+ ref_mu(mtile.ref_state)[:,1]

    thermo = thermodynamic_tuple.(s_total, xi_total, mu_total)
    q_v = [x[1] for x in thermo]    # Total water vapor mixing ratio
    rho_d = [x[2] for x in thermo]  # Dry air density
    Tk = [x[3] for x in thermo]     # Temperature in K
    p = [x[4] for x in thermo]      # Total air pressure
    q_c = inv_mu_transform.(mu_c)                # Condensate mixing ratio
    q_r = 0.0 #inv_mu_transform.(mu_r .- mu_c)               # Precipitation mixing ratio
    q_l = q_c .+ q_r                # Liquid mixing ratio
    q_sat = q_sat_liquid.(Tk, p)
    Q_s = Q_s_factor.(Tk, p, q_v, q_l)

    q_sat = q_sat_liquid.(Tk, p)
    qss = q_v .- q_sat
    # Do the increment using explicit Euler integration
    tau_r = 0.25
    q_cond = (q_v .- q_sat .- qss) ./ (1.0 .+ Q_s)
    for i in 1:length(q_cond)
        if qss[i] < 0.0
            # Restrict spurious condensation if qss is negative
            if q_cond[i] > 0.0
                q_cond[i] = 0.0
            else
                # Restrict adjustment to available condensate
                q_cond[i] = max(-q_c[i], q_cond[i])
            end
        else
            # Restrict condensation to available water vapor
            q_cond[i] = min(q_v[i], q_cond[i])
        end
    end

    mu .= @. mu - tau_r * dmudq(mu_total, q_v) * q_cond
    mu_c .= @. mu_c + tau_r * dmudq(mu_c, q_c) * q_cond
    s .= @. s + tau_r * s_condensation(q_cond, Tk, rho_d, q_v, q_l, p)

    # Incorrect implicit method
    #dq = @. tau_r * ( ((2.0 * Q_s - 1.0) * q_v) - (0.75 * Q_s * qv_n) + q_sat + qss) / (1.0 + (1.25 * Q_s * tau_r))

end

"""
    condensation_adjustment_new(mtile, colstart, colend, t)

Perform a saturation adjustment using an advected saturation ratio variable with
reference state separation. Updates entropy (`s`), total water (`mu`), and cloud
water (`mu_c`) in place. Includes both cloud and rain water in the liquid budget.

# Arguments
- `mtile::ModelTile`: Model tile containing prognostic and reference state variables
- `colstart::Int64`: Starting index of the column range to adjust
- `colend::Int64`: Ending index of the column range to adjust
- `t::Int64`: Current time step index
"""
function condensation_adjustment_new(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    # Calculate the condensation rate from the advected variables
    s_index = mtile.model.grid_params.vars["s"]
    s = view(mtile.var_np1,colstart:colend,s_index)

    # Xi is not modified
    xi_index = mtile.model.grid_params.vars["xi"]
    xi = view(mtile.var_np1,colstart:colend,xi_index)

    mu_index = mtile.model.grid_params.vars["mu"]
    mu = view(mtile.var_np1,colstart:colend,mu_index)

    mu_c_index = mtile.model.grid_params.vars["mu_c"]
    mu_c = view(mtile.var_np1,colstart:colend,mu_c_index)

    mu_r_index = mtile.model.grid_params.vars["mu_r"]
    mu_r = view(mtile.var_np1,colstart:colend,mu_r_index)

    mu_sat_index = mtile.model.grid_params.vars["mu_sat"]
    mu_sat = view(mtile.var_np1,colstart:colend,mu_sat_index)

    # Get reference state
    s_total = s .+ ref_entropy(mtile.ref_state)[:,1]
    xi_total = xi .+ ref_xi(mtile.ref_state)[:,1]
    mu_total = mu .+ ref_mu(mtile.ref_state)[:,1]
    satbar = ref_sat(mtile.ref_state)[:,1]

    thermo = thermodynamic_tuple.(s_total, xi_total, mu_total)
    q_v = [x[1] for x in thermo]    # Total water vapor mixing ratio
    rho_d = [x[2] for x in thermo]  # Dry air density
    Tk = [x[3] for x in thermo]     # Temperature in K
    p = [x[4] for x in thermo]      # Total air pressure
    q_c = inv_mu_transform.(mu_c)                # Condensate mixing ratio
    q_r = inv_mu_transform.(mu_r)               # Precipitation mixing ratio
    q_l = q_c .+ q_r                # Liquid mixing ratio
    q_sat = q_sat_liquid.(Tk, p)
    Q_s = Q_s_factor.(Tk, p, q_v, q_l)

    sat_ratio = inv_mu_transform.(mu_sat .+ satbar)
    #sat_ratio = max.(sat_ratio, 1.0e-6)
    q_sat = q_sat_liquid.(Tk, p)
    #qss = q_v .- q_sat
    qss = (q_sat .* sat_ratio) .- q_sat

    # Do the increment using explicit Euler integration
    tau_r = 0.25
    q_cond = (q_v .- q_sat .- qss) ./ (1.0 .+ Q_s)
    for i in 1:length(q_cond)
        if qss[i] < 0.0
            # Restrict spurious condensation if qss is negative
            if q_cond[i] > 0.0
                q_cond[i] = 0.0
            else
                # Restrict adjustment to available condensate
                q_cond[i] = max(-q_c[i], q_cond[i])
            end
        else
            # Restrict condensation to available water vapor
            q_cond[i] = min(q_v[i], q_cond[i])
        end
    end

    mu .= @. mu - tau_r * dmudq(mu_total, q_v) * q_cond
    mu_c .= @. mu_c + tau_r * dmudq(mu_c, q_c) * q_cond
    s .= @. s + tau_r * s_condensation(q_cond, Tk, rho_d, q_v, q_l, p)

end

"""
    condensation_adjustment_new_rhod(mtile, colstart, colend, t)

Linear dry-air-density variant of [`condensation_adjustment_new`](@ref) for the
`primitive_equation_XZ_rhod` set: reads the density perturbation from the `"rho_d"`
slot and reconstructs the thermodynamic state via [`thermodynamic_tuple_rhod`](@ref)
(`rho_d = rho_d' + rhobar`) instead of `dry_density(xi + xibar)`. The density itself
is not modified — only `mu`, `mu_c`, `s`.
"""
function condensation_adjustment_new_rhod(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    # Calculate the condensation rate from the advected variables
    s_index = mtile.model.grid_params.vars["s"]
    s = view(mtile.var_np1,colstart:colend,s_index)

    # Density (rho_d') is not modified
    rho_d_index = mtile.model.grid_params.vars["rho_d"]
    rho_dp = view(mtile.var_np1,colstart:colend,rho_d_index)

    mu_index = mtile.model.grid_params.vars["mu"]
    mu = view(mtile.var_np1,colstart:colend,mu_index)

    mu_c_index = mtile.model.grid_params.vars["mu_c"]
    mu_c = view(mtile.var_np1,colstart:colend,mu_c_index)

    mu_r_index = mtile.model.grid_params.vars["mu_r"]
    mu_r = view(mtile.var_np1,colstart:colend,mu_r_index)

    mu_sat_index = mtile.model.grid_params.vars["mu_sat"]
    mu_sat = view(mtile.var_np1,colstart:colend,mu_sat_index)

    # Get reference state
    s_total = s .+ ref_entropy(mtile.ref_state)[:,1]
    rho_d = rho_dp .+ ref_rho_d(mtile.ref_state)[:,1]
    mu_total = mu .+ ref_mu(mtile.ref_state)[:,1]
    satbar = ref_sat(mtile.ref_state)[:,1]

    thermo = thermodynamic_tuple_rhod.(s_total, rho_d, mu_total)
    q_v = [x[1] for x in thermo]    # Total water vapor mixing ratio
    Tk = [x[3] for x in thermo]     # Temperature in K
    p = [x[4] for x in thermo]      # Total air pressure
    q_c = inv_mu_transform.(mu_c)                # Condensate mixing ratio
    q_r = inv_mu_transform.(mu_r)               # Precipitation mixing ratio
    q_l = q_c .+ q_r                # Liquid mixing ratio
    q_sat = q_sat_liquid.(Tk, p)
    Q_s = Q_s_factor.(Tk, p, q_v, q_l)

    sat_ratio = inv_mu_transform.(mu_sat .+ satbar)
    qss = (q_sat .* sat_ratio) .- q_sat

    # Do the increment using explicit Euler integration
    tau_r = 0.25
    q_cond = (q_v .- q_sat .- qss) ./ (1.0 .+ Q_s)
    for i in 1:length(q_cond)
        if qss[i] < 0.0
            if q_cond[i] > 0.0
                q_cond[i] = 0.0
            else
                q_cond[i] = max(-q_c[i], q_cond[i])
            end
        else
            q_cond[i] = min(q_v[i], q_cond[i])
        end
    end

    mu .= @. mu - tau_r * dmudq(mu_total, q_v) * q_cond
    mu_c .= @. mu_c + tau_r * dmudq(mu_c, q_c) * q_cond
    s .= @. s + tau_r * s_condensation(q_cond, Tk, rho_d, q_v, q_l, p)

end

"""
    condensation_adjustment_pd(mtile, colstart, colend, t)

Partial-density variant of [`condensation_adjustment_new_rhod`](@ref) for the
`primitive_equation_XZ_rhod_pd` set. Reads the vapor and cloud *partial densities*
(`rho_v`, `rho_c`) and the dry-air density (`rho_d`), reconstructs the thermodynamic
state via [`thermodynamic_tuple_pd`](@ref) (`q_v = rho_v/rho_d`), and moves condensed
mass between vapor and cloud as `Δrho_v = -Δrho_c = -τ_r·rho_d·q_cond`. Because the
update is in partial densities, the cloud+vapor water mass `rho_v + rho_c` is conserved
exactly. The advected saturation ratio is recovered from the physical reference's raw
`satbar` rescaled into the transformed (`mu`) convention (linear-mu assumption, matching
the rest of the partial-density set). Densities themselves are not modified — only
`rho_v`, `rho_c`, and `s`.
"""
function condensation_adjustment_pd(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    s_index = mtile.model.grid_params.vars["s"]
    s = view(mtile.var_np1,colstart:colend,s_index)

    # Density (rho_d') is not modified
    rho_d_index = mtile.model.grid_params.vars["rho_d"]
    rho_dp = view(mtile.var_np1,colstart:colend,rho_d_index)

    rho_v_index = mtile.model.grid_params.vars["rho_v"]
    rho_v = view(mtile.var_np1,colstart:colend,rho_v_index)

    rho_c_index = mtile.model.grid_params.vars["rho_c"]
    rho_c = view(mtile.var_np1,colstart:colend,rho_c_index)

    rho_r_index = mtile.model.grid_params.vars["rho_r"]
    rho_r = view(mtile.var_np1,colstart:colend,rho_r_index)

    mu_sat_index = mtile.model.grid_params.vars["mu_sat"]
    mu_sat = view(mtile.var_np1,colstart:colend,mu_sat_index)

    # Reference state (physical partial densities). Condensate may be absent
    # (MoistReferenceState ⇒ ref_rho_c is the scalar 0.0), so guard the accessor.
    refstate = mtile.ref_state
    rho_dbar = ref_rho_d(refstate)[:,1]
    rho_vbar = ref_rho_v(refstate)[:,1]
    rcbar = ref_rho_c(refstate)
    rho_cbar = rcbar === 0.0 ? zero(rho_dbar) : rcbar[:,1]
    satbar = mu_transform.(ref_sat(refstate)[:,1])   # raw → transformed (linear mu)

    s_total = s .+ ref_entropy(refstate)[:,1]
    rho_d = rho_dp .+ rho_dbar
    rho_v_total = rho_v .+ rho_vbar
    rho_c_total = rho_c .+ rho_cbar

    thermo = thermodynamic_tuple_pd.(s_total, rho_d, rho_v_total)
    q_v = [x[1] for x in thermo]    # Total water vapor mixing ratio
    Tk = [x[3] for x in thermo]     # Temperature in K
    p = [x[4] for x in thermo]      # Total air pressure
    q_c = rho_c_total ./ rho_d      # Cloud water mixing ratio
    q_r = rho_r ./ rho_d            # Rain water mixing ratio
    q_l = q_c .+ q_r                # Liquid mixing ratio
    q_sat = q_sat_liquid.(Tk, p)
    Q_s = Q_s_factor.(Tk, p, q_v, q_l)

    sat_ratio = inv_mu_transform.(mu_sat .+ satbar)
    qss = (q_sat .* sat_ratio) .- q_sat

    # Do the increment using explicit Euler integration
    tau_r = 0.25
    q_cond = (q_v .- q_sat .- qss) ./ (1.0 .+ Q_s)
    for i in 1:length(q_cond)
        if qss[i] < 0.0
            if q_cond[i] > 0.0
                q_cond[i] = 0.0
            else
                q_cond[i] = max(-q_c[i], q_cond[i])
            end
        else
            q_cond[i] = min(q_v[i], q_cond[i])
        end
    end

    # Move condensed mass between vapor and cloud partial densities (Δrho_v = -Δrho_c),
    # conserving rho_v + rho_c exactly.
    dmass = @. tau_r * rho_d * q_cond
    rho_v .= rho_v .- dmass
    rho_c .= rho_c .+ dmass
    s .= @. s + tau_r * s_condensation(q_cond, Tk, rho_d, q_v, q_l, p)

end

"""
    condensation_adjustment_sigma(mtile, colstart, colend, t)

Entropy-density (`σ = ρ_d·s`) variant of [`condensation_adjustment_pd`](@ref) for the
[`primitive_equation_XZ_sigma`](@ref) set. Identical saturation-adjustment logic, but slot 1 holds
`σ'` (variable `"sigma"`): the specific entropy is recovered as `s = (σ' + σ̂)/ρ_d` with
`σ̂ = ρ̂_d·ŝ`, and the entropy source acts on the density, `σ' += τ_r·ρ_d·s_condensation(...)`.
The vapor/cloud partial-density moves are unchanged (so `ρ_v + ρ_c` is conserved exactly).
"""
function condensation_adjustment_sigma(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    sigma_index = mtile.model.grid_params.vars["sigma"]
    sigmap = view(mtile.var_np1,colstart:colend,sigma_index)

    # Density (rho_d') is not modified
    rho_d_index = mtile.model.grid_params.vars["rho_d"]
    rho_dp = view(mtile.var_np1,colstart:colend,rho_d_index)

    rho_v_index = mtile.model.grid_params.vars["rho_v"]
    rho_v = view(mtile.var_np1,colstart:colend,rho_v_index)

    rho_c_index = mtile.model.grid_params.vars["rho_c"]
    rho_c = view(mtile.var_np1,colstart:colend,rho_c_index)

    rho_r_index = mtile.model.grid_params.vars["rho_r"]
    rho_r = view(mtile.var_np1,colstart:colend,rho_r_index)

    mu_sat_index = mtile.model.grid_params.vars["mu_sat"]
    mu_sat = view(mtile.var_np1,colstart:colend,mu_sat_index)

    refstate = mtile.ref_state
    rho_dbar = ref_rho_d(refstate)[:,1]
    rho_vbar = ref_rho_v(refstate)[:,1]
    rcbar = ref_rho_c(refstate)
    rho_cbar = rcbar === 0.0 ? zero(rho_dbar) : rcbar[:,1]
    sbar = ref_entropy(refstate)[:,1]
    satbar = mu_transform.(ref_sat(refstate)[:,1])   # raw → transformed (linear mu)

    rho_d = rho_dp .+ rho_dbar
    rho_v_total = rho_v .+ rho_vbar
    rho_c_total = rho_c .+ rho_cbar
    sigmabar = rho_dbar .* sbar
    s_total = (sigmap .+ sigmabar) ./ rho_d          # specific entropy s = σ/ρ_d

    thermo = thermodynamic_tuple_pd.(s_total, rho_d, rho_v_total)
    q_v = [x[1] for x in thermo]    # Total water vapor mixing ratio
    Tk = [x[3] for x in thermo]     # Temperature in K
    p = [x[4] for x in thermo]      # Total air pressure
    q_c = rho_c_total ./ rho_d      # Cloud water mixing ratio
    q_r = rho_r ./ rho_d            # Rain water mixing ratio
    q_l = q_c .+ q_r                # Liquid mixing ratio
    q_sat = q_sat_liquid.(Tk, p)
    Q_s = Q_s_factor.(Tk, p, q_v, q_l)

    sat_ratio = inv_mu_transform.(mu_sat .+ satbar)
    qss = (q_sat .* sat_ratio) .- q_sat

    # Do the increment using explicit Euler integration
    tau_r = 0.25
    q_cond = (q_v .- q_sat .- qss) ./ (1.0 .+ Q_s)
    for i in 1:length(q_cond)
        if qss[i] < 0.0
            if q_cond[i] > 0.0
                q_cond[i] = 0.0
            else
                q_cond[i] = max(-q_c[i], q_cond[i])
            end
        else
            q_cond[i] = min(q_v[i], q_cond[i])
        end
    end

    # Move condensed mass between vapor and cloud partial densities (Δrho_v = -Δrho_c),
    # conserving rho_v + rho_c exactly.
    dmass = @. tau_r * rho_d * q_cond
    rho_v .= rho_v .- dmass
    rho_c .= rho_c .+ dmass
    # Entropy source acts on the density: σ' += τ_r·ρ_d·s_condensation.
    sigmap .= @. sigmap + tau_r * rho_d * s_condensation(q_cond, Tk, rho_d, q_v, q_l, p)

end

"""
    autoconversion(q_c, rho_d)

Compute the autoconversion rate of cloud water to rain water. Cloud water exceeding
a threshold of 1 g/kg is converted to rain at a rate of 0.001 per second.

# Arguments
- `q_c`: Cloud water mixing ratio [kg/kg]
- `rho_d`: Dry air density [kg/m³]

# Returns
- `q_auto`: Autoconversion rate [kg/kg/s]

# References
- Ooyama (2001)
"""
function autoconversion(q_c, rho_d)

    # From Ooyama (2001)
    q_auto = 0.001*(q_c - 0.001)
    if q_auto < 0.0
        q_auto = 0.0
    end
    return q_auto
end

"""
    collection(q_c, q_r, rho_d, Tk)

Compute the collection (accretion) rate at which rain drops collect cloud droplets,
modulated by the ice fraction factor.

# Arguments
- `q_c`: Cloud water mixing ratio [kg/kg]
- `q_r`: Rain water mixing ratio [kg/kg]
- `rho_d`: Dry air density [kg/m³]
- `Tk`: Temperature [K]

# Returns
- `q_coll`: Collection rate [kg/kg/s]

# References
- Ooyama (2001)
"""
function collection(q_c, q_r, rho_d, Tk)

    # From Ooyama (2001)
    q_coll = 2.20* q_c * (q_r)^0.875 * f_ice(Tk)
    if q_coll < 0.0
        q_coll = 0.0
    end
    return q_coll
end

"""
    f_ice(Tk)

Compute the ice fraction factor that modulates microphysical process rates at
subfreezing temperatures. Currently returns 1.0 (ice effects disabled).

# Arguments
- `Tk`: Temperature [K]

# Returns
- Ice fraction factor [dimensionless], currently always 1.0

# References
- Ooyama (2001)
"""
function f_ice(Tk)

    # Turn this off for now
    return 1.0

    # From Ooyama (2001)
    #if Tk < 273.15
    #    return 0.2 + 0.8 * sech((273.15 - Tk)/5.0)
    #else
    #    return 1.0
    #end
end

"""
    df_icedz(Tk)

Compute the vertical derivative of the ice fraction factor with respect to height.
Used in the sedimentation flux divergence calculation. Returns zero for temperatures
at or above freezing.

# Arguments
- `Tk`: Temperature [K]

# Returns
- Vertical derivative of the ice fraction [1/m]

# References
- Ooyama (2001)
"""
function df_icedz(Tk)

    # From Ooyama (2001)
    if Tk < 273.15
        df_ice = -0.16 * (273.15 - Tk) * sech((273.15 - Tk)/5.0) * tanh((273.15 - Tk)/5.0)
        # Should account for the temperature gradient as well but neglecting it for now
        return df_ice
    else
        return 0.0
    end
end

"""
    rain_evaporation(q_r, rho_d, Tk, p)

Compute the rain evaporation coefficient, which is multiplied by the supersaturation
(qss) to obtain the actual evaporation rate. Accounts for ventilation effects and
thermodynamic constraints from vapor diffusivity and thermal conductivity.

# Arguments
- `q_r`: Rain water mixing ratio [kg/kg]
- `rho_d`: Dry air density [kg/m³]
- `Tk`: Temperature [K]
- `p`: Pressure [hPa]

# Returns
- `q_evap`: Rain evaporation coefficient [1/s] (multiply by qss to get rate)

# References
- Ooyama (2001)
"""
function rain_evaporation(q_r, rho_d, Tk, p)

    # Set the minimum cloud liquid mixing ratio for evaporation to occur
    #if q_r < 1.0e-8
    #    return 0.0
    #end
    # From Ooyama (2001)
    e_s = sat_pressure_liquid_buck(Tk, p)
    rho_vs = e_s / (Rv * Tk)
    rho_r = q_r * rho_d
    q_evap = (f_ventilation(q_r, rho_d, Tk) * rho_r^0.525)/(1.0e4*((2.03 * rho_vs) + (3.337/Tk)))
    if q_evap < 0.0
        q_evap = 0.0
    end
    # This is multiplied by qss so the 1/rho_d factor is already included
    return q_evap
end

"""
    f_ventilation(q_r, rho_d, Tk)

Compute the ventilation factor for rain drops, which enhances the evaporation rate
due to air flow around falling drops. Depends on the rain water content and the
ice fraction factor.

# Arguments
- `q_r`: Rain water mixing ratio [kg/kg]
- `rho_d`: Dry air density [kg/m³]
- `Tk`: Temperature [K]

# Returns
- `f_vent`: Ventilation factor [dimensionless]

# References
- Ooyama (2001)
"""
function f_ventilation(q_r, rho_d, Tk)

    # From Ooyama (2001)
    rho_r = q_r * rho_d
    f_vent = 1.6 + 30.39 * rho_r^0.2046 * f_ice(Tk)^1.5
    if f_vent < 0.0
        f_vent = 0.0
    end
    return f_vent
end

"""
    sedimentation(q_r, rho_d, Tk)

Compute the mass-weighted terminal fall velocity of rain drops. The velocity is
negative (downward) and depends on rain water content, air density, and the ice
fraction factor.

# Arguments
- `q_r`: Rain water mixing ratio [kg/kg]
- `rho_d`: Dry air density [kg/m³]
- `Tk`: Temperature [K]

# Returns
- `Vt`: Mass-weighted terminal velocity [m/s] (negative downward)

# References
- Ooyama (2001)
"""
function sedimentation(q_r, rho_d, Tk)

    # From Ooyama (2001)
    rho_r = q_r * rho_d
    Vt = -14.164 * rho_r^0.1364 * (rho_d0/rho_d)^0.5 * f_ice(Tk)
    return Vt
end

"""
    precipitation_flux(q_r, rho_d, Tk, q_r_z, xi_z)

Compute the vertical flux divergence of precipitation due to sedimentation. This
includes contributions from the vertical gradients of rain mixing ratio and dry
air density (via xi).

# Arguments
- `q_r`: Rain water mixing ratio [kg/kg]
- `rho_d`: Dry air density [kg/m³]
- `Tk`: Temperature [K]
- `q_r_z`: Vertical gradient of rain mixing ratio [kg/kg/m]
- `xi_z`: Vertical gradient of the mass variable xi [1/m]

# Returns
- `Vt_flux`: Precipitation flux divergence tendency [kg/kg/s]

# References
- Ooyama (2001)
"""
function precipitation_flux(q_r, rho_d, Tk, q_r_z, xi_z)

    # From Ooyama (2001)
    f_ice_term = f_ice(Tk)
    term1 = 0.6364 * rho_d^(-0.3636) * xi_z * q_r^(1.1364) * f_ice_term
    term2 = 1.1364 * rho_d^(-0.3636) * q_r^(0.1364) * q_r_z * f_ice_term
    #term3 = rho_d^(-0.3636) * q_r^(0.1364) * df_icedz(Tk)
    Vt_flux = -14.164 * rho_d0^0.5 * (term1 + term2)
    return Vt_flux
end

# ── Density-form warm-rain rates (total-energy set) ────────────────────────────
#
# The moist_compressible prognostics are partial densities, so the Ooyama (2001)
# Appendix A rates are used in their native density form [kg m^-3 s^-1] instead of
# the mixing-ratio wrappers above (which divide by rho_d for the transformed sets).
# Every rate guards rho_r with max(rho_r, 0): a spline undershoot raised to a
# fractional power is NaN, and the guards make negative excursions inert instead.

"Minimum rain density [kg/m³] below which the rain relaxation channel is inactive."
const RHO_R_MIN = 1.0e-8

"""
Dry-density floor [kg/m³] for the rate factors that divide by ρ_d or raise a
ρ_d ratio to a fractional power. Vigorous convection can momentarily undershoot
ρ_d at cloud edges (the first 6-h TC run died at rain onset from
`(ρ_d0/ρ_d)^{1/4}` with ρ_d = −0.08); like the `max(rho_r, 0)` guards, the
floor makes the excursion inert instead of a DomainError. 1e-2 kg/m³ is far
below any physical tropospheric value, so the floor only ever engages on
undershoots.
"""
const RHO_D_MIN = 1.0e-2

"""
    autoconversion_density(rho_c, rho_d)

Autoconversion of cloud to rain [kg m⁻³ s⁻¹], Ooyama (2001) eq. A.3:
`Q_auto = 0.001 (ρ_c − 0.001 ρ_d)`, clamped ≥ 0 (threshold 1 g/kg of cloud).
"""
autoconversion_density(rho_c, rho_d) = max(0.001 * (rho_c - (0.001 * rho_d)), 0.0)

"""
    collection_density(rho_c, rho_r, rho_d, Tk)

Collection (accretion) of cloud by rain [kg m⁻³ s⁻¹], Ooyama (2001) eq. A.4:
`Q_coll = 2.20 ρ_c (ρ_r/ρ_d)^0.875 f_ice`, clamped ≥ 0.
"""
collection_density(rho_c, rho_r, rho_d, Tk) =
    max(2.20 * rho_c * (max(rho_r, 0.0) / max(rho_d, RHO_D_MIN))^0.875 * f_ice(Tk), 0.0)

"""
    rain_terminal_velocity(rho_r, rho_d, Tk)

Mass-weighted terminal fall speed of rain [m/s, ≤ 0], Ooyama (2001) eq. A.1:
`W = −14.164 ρ_r^0.1364 (ρ_d0/ρ_d)^0.5 f_ice`. Zero at (or below) ρ_r = 0.
"""
rain_terminal_velocity(rho_r, rho_d, Tk) =
    -14.164 * max(rho_r, 0.0)^0.1364 * sqrt(rho_d0 / max(rho_d, RHO_D_MIN)) * f_ice(Tk)

"""
    f_ventilation_density(rho_r, Tk)

Bulk ventilation factor for falling rain [dimensionless], Ooyama (2001) eq. A.6:
`f_vent = 1.6 + 30.39 ρ_r^0.2046 f_ice^1.5`.
"""
f_ventilation_density(rho_r, Tk) =
    1.6 + (30.39 * max(rho_r, 0.0)^0.2046 * f_ice(Tk)^1.5)

"""
    rain_drop_radius(N_r, rho_r)

Mean rain drop radius [μm] for a monodisperse population of `N_r` [#/cm³] spherical
drops holding `rho_r` [kg/m³] of liquid: `ρ_r = N_r·10⁶ · (4/3)π ρ_l (r·10⁻⁶)³`.
The same closure as [`cloud_droplet_radius`](@ref), taken directly in density form.
Returns 0 for `N_r ≤ 0`.
"""
function rain_drop_radius(N_r, rho_r)

    N_r <= 0.0 && return 0.0
    kg_drop = max(rho_r, 0.0) / (N_r * 1.0e6)
    return 1.0e6 * (kg_drop * 3.0 / (4.0 * pi * rho_l))^(1.0 / 3.0)
end

"""
    invtau_rain(Tk, p_hPa, N_r, rho_r)

Inverse rain relaxation timescale `1/τ_r = 4π D_v N_r ⟨r_r f(r)⟩` [1/s] with the
monodisperse [`rain_drop_radius`](@ref) and the bulk ventilation factor
[`f_ventilation_density`](@ref) — the rain channel of the generalized supersaturation
relaxation `1/τ = 1/τ_c + 1/τ_r` (see reference/Scythe_moist_compressible.tex). The
units convention matches [`invtau_condensation`](@ref): `N_r` in #/cm³, radius in μm,
`D_v` in cm²/s. Returns 0 when `rho_r < RHO_R_MIN` or `N_r ≤ 0`, so rain-free air
never exchanges through this channel. The cloud-presence gate on the CONDENSATION
side of this channel lives in the caller (`qss_condensation_rates`), which zeroes
`1/τ_r` in cloud-free supersaturated air.
"""
function invtau_rain(Tk, p_hPa, N_r, rho_r)

    (rho_r < RHO_R_MIN || N_r <= 0.0) && return 0.0
    r_r = rain_drop_radius(N_r, rho_r)
    return invtau_condensation(Tk, p_hPa, N_r, r_r) * f_ventilation_density(rho_r, Tk)
end

# ── Exponential (Marshall-Palmer) rain DSD: tau-only closure ────────────────────
#
# n(D) = N_0 exp(-lambda D) with a fixed intercept N_0 [m^-4] (Marshall & Palmer
# 1948; the classic value is 8e6). Only the phase-change timescale changes: the
# DSD-integrated diffusional moment and ventilation replace the monodisperse
# fixed-N_r closure, while Ooyama's bulk terminal velocity and collection — which
# were themselves fit for this DSD at N_0 = 8e6 — are retained. Selected by
# physical_params[:N_0] > 0 (see `qss_condensation_rates`).

"Per-drop fall-speed coefficient a_v [m^0.5/s] in V(D) = a_v sqrt(D) sqrt(rho_d0/rho_d)."
const MP_AV = 130.0
"Kinematic viscosity of air [m^2/s] in the ventilation Reynolds number."
const MP_NU = 1.46e-5
"Schmidt number to the one-third power in the ventilation factor."
const MP_SC13 = 0.84
"Gamma(11/4): the exponential-DSD moment of D^{7/4} in the ventilation integral."
const MP_GAMMA_11_4 = 1.6083594219855456

"""
    mp_slope(rho_r, N_0)

Slope `λ` [1/m] of the exponential rain DSD `n(D) = N_0 exp(-λD)` holding `rho_r`
[kg/m³] of liquid: `ρ_r = ∫ (π/6) ρ_l D³ n dD = π ρ_l N_0 / λ⁴`, so
`λ = (π ρ_l N_0 / ρ_r)^{1/4}`. Non-positive `rho_r` is an empty DSD (`λ = Inf`),
which keeps fractional powers of spline undershoots finite.
"""
function mp_slope(rho_r, N_0)

    rho_r <= 0.0 && return Inf
    return (pi * rho_l * N_0 / rho_r)^0.25
end

"""
    f_ventilation_mp(lambda, rho_d, Tk)

DSD-mean ventilation factor `⟨D f_v⟩/⟨D⟩` [dimensionless] for the exponential rain
DSD, with the per-drop `f_v(D) = 0.78 + 0.308 Sc^{1/3} Re^{1/2}`,
`Re = V(D) D / ν`, and `V(D) = a_v √D √(ρ_d0/ρ_d) f_ice`:

    f̄ = 0.78 + 0.308 Sc^{1/3} (a_v/ν)^{1/2} (ρ_d0/ρ_d)^{1/4} Γ(11/4) λ^{-3/4} f_ice^{1/2}

Since `λ ∝ ρ_r^{-1/4}`, the enhancement grows as `ρ_r^{3/16}` — the DSD-exact
analogue of the bulk exponent 0.2046 in [`f_ventilation_density`](@ref).
"""
f_ventilation_mp(lambda, rho_d, Tk) =
    0.78 + (0.308 * MP_SC13 * sqrt(MP_AV / MP_NU) *
            (rho_d0 / max(rho_d, RHO_D_MIN))^0.25 *
            MP_GAMMA_11_4 * lambda^-0.75 * sqrt(f_ice(Tk)))

"""
    invtau_rain_mp(Tk, p_hPa, N_0, rho_r, rho_d)

Inverse rain relaxation timescale [1/s] for the exponential (Marshall-Palmer) DSD:
`∫ 2π D_v D n(D) f_v(D) dD = (2π D_v N_0/λ²) f̄`. The diffusional moment is exactly
the monodisperse [`invtau_condensation`](@ref) evaluated at the DSD total number
`N_T = N_0/λ` and mean radius `r̄ = 1/(2λ)` (`N_T r̄ = N_0/2λ²`), so the same
plumbing — including its #/cm³ and micron units convention — is reused, times the
DSD-mean ventilation [`f_ventilation_mp`](@ref). Guards match [`invtau_rain`](@ref):
inert below `RHO_R_MIN` or for `N_0 ≤ 0`; the condensation-side cloud gate lives in
the caller (`qss_condensation_rates`), unchanged — the MP rate `∝ ρ_r^{1/2} f̄` is
still non-Lipschitz at zero rain.
"""
function invtau_rain_mp(Tk, p_hPa, N_0, rho_r, rho_d)

    (rho_r < RHO_R_MIN || N_0 <= 0.0) && return 0.0
    lambda = mp_slope(rho_r, N_0)
    N_eff = 1.0e-6 * N_0 / lambda        # DSD total number [#/cm^3]
    r_eff = 1.0e6 / (2.0 * lambda)       # DSD mean radius [microns]
    return invtau_condensation(Tk, p_hPa, N_eff, r_eff) *
           f_ventilation_mp(lambda, rho_d, Tk)
end

# ── Two-moment warm rain: the ISHMAEL / Morrison exponential-DSD closure ───────
#
# Selected by `options[:rain_moments] = 2`, which adds the prognostic rain NUMBER
# density n_r [#/m^3] as a slot of the moist-compressible set. Under that option the
# WHOLE rain closure switches to the forms below; the single-moment (Ooyama) family
# above is untouched and remains the default.
#
# Ported from `tools/ishmael_fortran_driver/module_mp_jensen_ishmael.F` (the CM1 r21.1
# copy of Jensen et al.'s ISHMAEL), whose warm-rain block is Morrison's. Every function
# cites the Fortran lines it came from. Two conventions differ from the Fortran and are
# uniform here:
#
#  * DENSITY FORM. The Fortran carries mixing ratios (`qr` [kg/kg], `nr` [# /kg]); the
#    driver carries partial densities (`rho_r` [kg/m^3], `n_r` [#/m^3]). The conversion
#    is by the DRY density (`q = rho/rho_d`), the same convention `q_c = rho_c/rho_d`
#    already uses throughout this file, and `rho_d` also stands in for the Fortran's
#    moist `rhoair` in the fall-speed and ventilation factors. The exponential-DSD slope
#    is invariant under the conversion (`nr/qr == n_r/rho_r`), which is why
#    [`ishmael_rain_lambda`](@ref) — including its `LAMMINR`/`LAMMAXR` clamp and the
#    `nr` re-diagnosis — is REUSED at the boundary rather than reimplemented.
#  * NO `dt` ANYWHERE. The Fortran's over-depletion limiters (`min(NPRC1,NPRC)` with
#    `NPRC <= nc/dt`, the `max(-1,·)` on the evaporation number loss, the saturation
#    re-check on `pre`) are all `Δt`-dependent modifications of a RATE, which is exactly
#    the defect `qss_condensation_rates` documents under "No limiters". They are not
#    ported. The thresholds that are pure state tests (`qc >= 1e-6`, `qr >= 1e-8`, the
#    9.1 m/s fall-speed cap) ARE ported.
#
# Negative-argument safety follows the rest of this file: every rate is `max(·,0)`-guarded
# on the water it consumes and returns an exact `0.0` below its threshold, so a spline
# undershoot is inert rather than a DomainError.
#
# There is no `f_ice` factor here. ISHMAEL's warm-rain block is liquid-only by
# construction — its ice is a separate set of categories — so the Ooyama bulk ice
# fraction has no place in it.

"Cloud mixing ratio [kg/kg] below which KK2000 autoconversion is exactly zero (line 1727)."
const RAIN_2M_QC_AUTO = 1.0e-6
"""
Mixing ratio [kg/kg] below which KK2000 accretion and Beheng self-collection are exactly
zero (lines 1737, 1745).
"""
const RAIN_2M_Q_MIN = 1.0e-8
"Rain fall-speed cap [m/s] applied to both moments (lines 2246-2247)."
const RAIN_2M_VT_MAX = 9.1
"""
Mass [kg] of the 25 micron-RADIUS drop KK2000 assigns to each autoconverted raindrop,
`(4/3)π ρ_w (25e-6)^3` (line 1730). Dividing the mass rate by it gives the number rate.
"""
const RAIN_2M_M_AUTO = (4.0 / 3.0) * ISHMAEL_PI * ISHMAEL_RHOW * (25.0e-6)^3
"Γ(1+BR) — the number-weighted fall-speed moment of the exponential DSD (line 2244)."
const RAIN_2M_GAMMA_1BR = gamma(1.0 + ISHMAEL_BR)
"Γ(4+BR) — the mass-weighted fall-speed moment of the exponential DSD (line 2245)."
const RAIN_2M_GAMMA_4BR = gamma(4.0 + ISHMAEL_BR)
"Γ(5/2 + BR/2) — the ventilation moment of the exponential DSD (line 1760)."
const RAIN_2M_GAMMA_VENT = gamma(2.5 + (0.5 * ISHMAEL_BR))

"""
    rain_dsd_2m(rho_r, n_r, rho_d) -> (q_r, lamr, n0rr, n_r)

Exponential rain DSD `n(D) = n0rr exp(-lamr D)` in DENSITY form: the slope `lamr` [1/m],
the intercept `n0rr` [m⁻⁴] and the clamp-consistent number density `n_r` [#/m³], plus the
rain mixing ratio `q_r` [kg/kg] the ISHMAEL thresholds are stated in.

The single implementation of the clamp lives in [`ishmael_rain_lambda`](@ref) (Fortran
lines 1707-1722, the block duplicated five times there); this is the density-form boundary
around it. `lamr` itself is conversion-invariant — the Fortran forms it from `nr/qr`, which
equals `n_r/rho_r` — so only `n0rr` and `n_r` carry a factor of `rho_d`.

Both water arguments are floored at zero, and a rain-free point returns `lamr = LAMMAXR`
with `n0rr = n_r = 0.0`, so the callers' thresholds see an empty distribution rather than
a `NaN`.
"""
@inline function rain_dsd_2m(rho_r, n_r, rho_d)

    rd = max(rho_d, RHO_D_MIN)
    q_r = max(rho_r, 0.0) / rd
    dsd = ishmael_rain_lambda(q_r, max(n_r, 0.0) / rd)
    return (q_r = q_r, lamr = dsd.lamr, n0rr = dsd.n0rr * rd, n_r = dsd.nr * rd)
end

"""
Smallest and largest MEAN DROP MASS [kg] the exponential closure admits: the mean mass of an
exponential DSD is `ρ_r/n_r = π ρ_w/λ³`, so the `LAMMAXR`/`LAMMINR` clamp of
[`ishmael_rain_lambda`](@ref) bounds it to `[π ρ_w/LAMMAXR³, π ρ_w/LAMMINR³]`
(`2.5e-11` to `6.9e-5` kg). The `:local` rain population seed clamps the neighbour's mean
drop mass into this range ([`rain_population_number`](@ref)).
"""
const RAIN_2M_M_MIN = ISHMAEL_PI * ISHMAEL_RHOW / ISHMAEL_LAMMAXR^3
@doc (@doc RAIN_2M_M_MIN)
const RAIN_2M_M_MAX = ISHMAEL_PI * ISHMAEL_RHOW / ISHMAEL_LAMMINR^3

"""
    rain_population_present(rho_r, rho_d) -> Bool

Whether the two-moment rain closure sees rain MASS at a point: `q_r = max(ρ_r,0)/ρ_d` is not
below [`RAIN_2M_Q_MIN`](@ref), formed exactly as [`rain_dsd_2m`](@ref) forms it. It is the
complement of the `dsd.q_r < RAIN_2M_Q_MIN` early return of every DSD consumer (fall speeds,
`invtau_rain_2m`, self-collection), so a point this calls rain is one those consumers act on.

An "n0" point of the rain population reconciliation (`options[:rain_population_source]`) is
`rain_population_present(ρ_r, ρ_d) && n_r ≤ 0` on the recovered carried number.
"""
@inline rain_population_present(rho_r, rho_d) =
    !(max(rho_r, 0.0) / max(rho_d, RHO_D_MIN) < RAIN_2M_Q_MIN)

"""
    rain_population_number(rho_r, rho_d, seed, N0, m_nb) -> n_fb [#/m³]

The DIAGNOSED rain number of the rain population reconciliation
(`options[:rain_population_source]`): the population a point carrying rain mass `rho_r`
[kg/m³] and no carried number stands for, per `options[:rain_population_seed]`:

  * `:mp` — fixed-intercept Marshall-Palmer at `N0` [m⁻⁴], the number diagnosed from the
    mass: `n = N0/λ`, `λ = (π ρ_w N0/ρ_r)^{1/4}` ([`mp_slope`](@ref)). `N0` is the intercept the
    model's single-moment rain and its reflectivity output use (`physical_params[:N_0]`, else
    [`REFL_N0_DEFAULT`](@ref); [`rain_mp_intercept`](@ref)), so such a point behaves like
    single-moment rain: small mass, small drops (`1/λ` = 79 μm at 1e-6 kg/m³, 447 μm at 1e-3
    at `N0 = 8e6`).
  * `:local` — the mean drop mass `m_nb = ρ_r/n_r` of the nearest LIVE rain point of the same
    column (the analogue of the ice `:local` seed), clamped into
    `[RAIN_2M_M_MIN, RAIN_2M_M_MAX]`; `n = ρ_r/m`. `m_nb ≤ 0` (no live point in the column)
    falls back to `:mp`.
  * `:embryo` — one 25 μm drop per [`RAIN_2M_M_AUTO`](@ref), `n = ρ_r/RAIN_2M_M_AUTO`, the
    convention autoconversion and the ice population device's warm branch already use for a
    mass that arrives with no number of its own.

The number is returned CLAMP-CONSISTENT: it is passed through [`rain_dsd_2m`](@ref), so where
the rule lands outside the `LAMMINR`/`LAMMAXR` range the closure's own re-diagnosed number is
returned and the seeded population is a fixed point of the clamp (inside the range the value is
the rule's, to rounding). `0.0` where [`rain_population_present`](@ref) is false. Pure, `Δt`-free.
"""
@inline function rain_population_number(rho_r, rho_d, seed::Symbol, N0, m_nb)
    rain_population_present(rho_r, rho_d) || return 0.0
    r = max(rho_r, 0.0)
    if seed === :embryo
        n = r / RAIN_2M_M_AUTO
    elseif seed === :local && m_nb > 0.0
        n = r / clamp(m_nb, RAIN_2M_M_MIN, RAIN_2M_M_MAX)
    else
        n = N0 / mp_slope(r, N0)
    end
    return rain_dsd_2m(r, n, rho_d).n_r
end

"""
    rain_autoconversion_2m(rho_c, rho_d, N_c) -> (Qdot, Ndot)

Khairoutdinov & Kogan (2000) autoconversion of cloud to rain in density form (Fortran
lines 1726-1734), returning the MASS rate [kg m⁻³ s⁻¹] and the rain NUMBER source
[# m⁻³ s⁻¹]:

    PRC   = 1350 q_c^2.47 N_c^{-1.79}          [1/s]   (line 1728)
    Qdot  = PRC ρ_d                            [kg m^-3 s^-1]
    Ndot  = Qdot / RAIN_2M_M_AUTO              [# m^-3 s^-1]  (line 1730)

`N_c` is the cloud droplet number in **#/cm³**, the same unit — and, as the driver calls
it, the same VALUE — the cloud condensation channel's `max_N_c` carries. The Fortran
hardcodes 200 cm⁻³ (line 1031) instead; taking the number from the existing closure keeps
one cloud droplet population per column rather than two that disagree, and a run that
wants ISHMAEL's value sets `physical_params[:max_N_c] = 200.0`. The Fortran's exponent
argument `(nc/1e6·ρ_air)` IS this quantity: `nc` is #/kg there, so `nc·ρ_air` is #/m³ and
the `1e6` converts to #/cm³.

Exactly `(0.0, 0.0)` below `q_c = RAIN_2M_QC_AUTO`, and for `N_c <= 0`.

The Fortran's companion `NPRC` (the CLOUD number sink) and the `NPRC1 = min(NPRC1, NPRC)`
cross-limit are not ported: `NPRC` is only meaningful with a prognostic cloud number,
which this scheme does not carry, and its own `min(NPRC, nc/dt)` clamp is `Δt`-dependent.
"""
@inline function rain_autoconversion_2m(rho_c, rho_d, N_c)

    rd = max(rho_d, RHO_D_MIN)
    q_c = max(rho_c, 0.0) / rd
    (q_c < RAIN_2M_QC_AUTO || N_c <= 0.0) && return (0.0, 0.0)
    Qdot = 1350.0 * q_c^2.47 * N_c^(-1.79) * rd
    return (Qdot, Qdot / RAIN_2M_M_AUTO)
end

"""
    rain_accretion_2m(rho_c, rho_r, rho_d)

Khairoutdinov & Kogan (2000) accretion of cloud water by rain in density form [kg m⁻³ s⁻¹]
(Fortran lines 1736-1742): `PRA = 67 (q_c q_r)^1.15`, times `ρ_d`.

Number-neutral, deliberately: ISHMAEL computes `NPRA` on line 1741 and never uses it (its
own comment says so, because `nc` is not prognosed), and accretion cannot change the rain
number in any case — it grows existing drops.

Exactly `0.0` unless BOTH mixing ratios reach `RAIN_2M_Q_MIN`.
"""
@inline function rain_accretion_2m(rho_c, rho_r, rho_d)

    rd = max(rho_d, RHO_D_MIN)
    q_c = max(rho_c, 0.0) / rd
    q_r = max(rho_r, 0.0) / rd
    (q_c < RAIN_2M_Q_MIN || q_r < RAIN_2M_Q_MIN) && return 0.0
    return 67.0 * (q_c * q_r)^1.15 * rd
end

"""
    rain_selfcollection_2m(rho_r, n_r, rho_d)

Rain self-collection (Beheng 1994) with the Verlinde & Cotton (1993) breakup rolloff, in
density form [# m⁻³ s⁻¹] and always `<= 0` (Fortran lines 1744-1753):

    dum   = 1                                    for 1/lamr <  300 μm
    dum   = 2 − exp(2300 (1/lamr − 300e-6))      for 1/lamr >= 300 μm
    Ndot  = −5.78 dum n_r ρ_r

The density form is exact, not approximate: the Fortran's `−5.78 dum·nr·qr·ρ_air` is a
`#/kg/s` rate, and multiplying it by `ρ_air` to get `#/m³/s` cancels the two conversion
factors in `nr·qr` against it, leaving the product of the two densities. Breakup can drive
`dum` negative at large drop sizes, which flips the sign and makes the term a number
SOURCE — that is the intended Verlinde-Cotton behaviour and is not clipped.

Exactly `0.0` below `q_r = RAIN_2M_Q_MIN`, and exactly `0.0` for `n_r <= 0`.

# The rain POPULATION GATE, on the one warm-path kernel that needs it

This is the only two-moment warm closure whose rate is a number SOURCE read off the
DIAGNOSED distribution rather than off the carried number, and both halves of that matter
where the two rain moments decorrelate. [`rain_dsd_2m`](@ref) floors the number at `QNSMALL`
and clamps the slope, so a rain slot that has rung to mass-without-number is handed back as
2800 μm drops (`lamr = LAMMINR`) with `n0rr` and `n_r` re-diagnosed from the MASS — and at
that mean size the breakup rolloff is `dum = 2 − e^{5.75} = −312`, which flips the sign and
makes this term create drops where the transport is carrying none. The result is not large
(`~1e-10 # m⁻³ s⁻¹` at the O01 anvil top) but it is the wrong kind of small: it is number
without activation, and once the slot is positive again the DSD consumers that gate on
`n_r > 0` — Bigg freezing above all — see a population to act on
(reference/FINDINGS_ISHMAEL_S8S9.md §5i, §5j).

So the carried number is tested first: no drops, no collisions between drops, and no
breakup of drops that are not there. Like the minimum-crystal bound on the ice number
sources this carries NO off-switch — `options[:rain_population_gate]` is the switch on the
Bigg call, which is a kernel-level gate on a verbatim port; this is an invariant of a
closure written here, and it is stated the same way its sibling
[`rain_number_evaporation_2m`](@ref) already states it. BITWISE INERT for `n_r > 0`, which
is all healthy rain: the test is not taken and the arithmetic below is what it always was.
The other two DSD consumers need nothing — `invtau_rain_2m` and `rain_fall_speeds_2m` are
bounded by the same clamp rather than exposed by it; see their docstrings.

Under the RAIN POPULATION reconciliation (`options[:rain_population_source]`, default on with
two-moment rain)
the driver still hands this function the CARRIED number, so the gate stays an exact zero at an
n0 point: the diagnosed population there is a function of the mass alone, its number follows
the mass through the diagnosis, and a collision sink computed on it would be applied to a
carried number that holds no drops — digging the lobe the population source is refilling.
"""
@inline function rain_selfcollection_2m(rho_r, n_r, rho_d)

    n_r > 0.0 || return 0.0
    dsd = rain_dsd_2m(rho_r, n_r, rho_d)
    dsd.q_r < RAIN_2M_Q_MIN && return 0.0
    d_mean = 1.0 / dsd.lamr
    dum = d_mean < 300.0e-6 ? 1.0 : 2.0 - exp(2300.0 * (d_mean - 300.0e-6))
    return -5.78 * dum * dsd.n_r * max(rho_r, 0.0)
end

"""
    rain_fall_speeds_2m(rho_r, n_r, rho_d) -> (w_m, w_n)

Mass-weighted and number-weighted rain fall speeds [m/s, `<= 0`] for the exponential DSD
(Fortran lines 2244-2247), with `arn = AR (R0/ρ_air)^{1/2}` (line 1016):

    w_m = −min(arn Γ(4+BR) / 6 / lamr^BR, 9.1)
    w_n = −min(arn Γ(1+BR)     / lamr^BR, 9.1)

Returned NEGATIVE (downward), the sign convention [`rain_terminal_velocity`](@ref) already
uses, so the driver's `F = max(ρ,0)·w` is unchanged.

`|w_m| > |w_n|` always below the cap, because `Γ(4+BR)/6 > Γ(1+BR)` for `BR = 0.5`
(1.6684 vs 0.8862): mass falls faster than number, which IS size sorting — the physical
content the second moment buys. Both are capped at 9.1 m/s, and the cap can make them
equal at very large drop sizes.

Exactly `(0.0, 0.0)` below `q_r = RAIN_2M_Q_MIN`, so rain-free air has no flux.

# At `n_r <= 0`: CLAMP-BOUNDED, ungated, and reconcilable

Called with `n_r <= 0` (the driver with `options[:rain_population_source] = false`), a
rain slot carrying mass with no carried number gets the floored, `LAMMINR`-clamped DSD out
of [`rain_dsd_2m`](@ref) — 2800 μm drops — and both speeds then sit on the 9.1 m/s cap. That
is the fastest the scheme can fall, and it is INDEPENDENT of the mass, which is the shape of
the defect the ice population gate exists to forbid. What makes it a bounded exposure rather
than a phantom one is the OTHER end of the same clamp: at `q_r = 1e-8` kg/kg and `ρ_d = 0.3`
kg/m³, every number from 1e2 to 1e7 m⁻³ puts `lamr` on `LAMMAXR` and returns
`(−2.665, −1.218)` m/s, so the whole exposure is a factor of 3.4 on `w_m` (9.1 / 2.665) and
7.5 on `w_n`, with no dependence on anything that can run away. Nothing is created: the flux
is `ρ_r·w`, linear in a mass that is really there.

It is therefore left UNGATED, and that is a choice with a reason on both sides. Zeroing the
speed would stop the mass falling at all, and the gate would strand the mass in the slot
instead of bounding it. `rain_number_evaporation_2m` and `rain_selfcollection_2m` gate because
they are number rates on a population that is not there; a fall speed here moves mass that is.

The measured cost of the clamp (reference/session_2026-11_psd_aerosol/nr_zero/FINDINGS.md):
these n0 points hold 2-25 % of the rain mass in the warm XZ case and 35-40 % in the cylinder
and the TC, all of it falling at the cap with zero number flux. The RAIN POPULATION
reconciliation (`options[:rain_population_source]`, default on with two-moment rain;
`_rain_population_diag!` and
`_rain_population_reconcile!` in `moist_compressible.jl`) is the rain's counterpart of the
ice device: with it on the driver calls this function with the DIAGNOSED population `n_fb` at
an n0 point ([`rain_population_number`](@ref)) rather than the carried zero, so the mass falls
at the speed of the drops it stands for, while a number source returns the carried number.
This function itself is unchanged; the clamp still bounds every live population.
"""
@inline function rain_fall_speeds_2m(rho_r, n_r, rho_d)

    dsd = rain_dsd_2m(rho_r, n_r, rho_d)
    dsd.q_r < RAIN_2M_Q_MIN && return (0.0, 0.0)
    rd = max(rho_d, RHO_D_MIN)
    arn = ISHMAEL_AR * sqrt(ISHMAEL_R0 / rd)
    lam_br = dsd.lamr^ISHMAEL_BR
    w_m = -min(arn * RAIN_2M_GAMMA_4BR / 6.0 / lam_br, RAIN_2M_VT_MAX)
    w_n = -min(arn * RAIN_2M_GAMMA_1BR / lam_br, RAIN_2M_VT_MAX)
    return (w_m, w_n)
end

"""
    invtau_rain_2m(Tk, p_hPa, rho_r, n_r, rho_d)

Ventilated inverse rain relaxation timescale [1/s] for the PROGNOSTIC exponential DSD —
ISHMAEL's `epsr` (Fortran lines 1755-1763), in density form:

    1/τ_r = 2π n0rr D_v [ F1R/lamr² + F2R (arn ρ_air/μ)^{1/2} Sc^{1/3} Γ(5/2+BR/2)
                                      / lamr^{5/2+BR/2} ]

with ISHMAEL's own air properties (lines 1015-1019), which are used rather than this
file's Pruppacher-Klett `vapor_diffusivity` because the whole closure is the ISHMAEL one
and the ventilation coefficients were fitted against these:

    μ  = 1.496e-6 T^1.5/(T+120)      [kg m^-1 s^-1]   dynamic viscosity
    D_v = 8.794e-5 T^1.81/p          [m^2 s^-1]       p in PASCALS
    Sc  = μ/(ρ_air D_v)

This is the two-moment sibling of [`invtau_rain`](@ref) (monodisperse, fixed `N_r`) and
[`invtau_rain_mp`](@ref) (exponential DSD at a FIXED intercept `N_0`). The difference from
the latter is that `n0rr` is now diagnosed from the prognostic (`ρ_r`, `n_r`) pair rather
than prescribed, so the evaporation timescale responds to the drop SIZE the scheme is
actually carrying.

Returned non-negative and exactly `0.0` below `q_r = RAIN_2M_Q_MIN`. The condensation-side
cloud gate lives in the caller [`qss_condensation_rates`](@ref), unchanged.

# At `n_r <= 0`: CLAMP-BOUNDED, in the conservative direction

The floored, `LAMMINR`-clamped DSD [`rain_dsd_2m`](@ref) returns for a mass-without-number
rain slot re-diagnoses `n0rr = lamr⁴ q_r/(π ρ_w)` from the MASS, so `1/τ_r` stays exactly
proportional to `q_r` — it cannot outlive the mass, and it is a SINK on the reservoir it is
proportional to, never a source. It is also the SMALLEST value the clamp range admits, since
`1/τ_r ∝ lamr² q_r F1R + lamr^{1.25} q_r F2R(·)` is increasing in `lamr`: measured at
`q_r = 1e-8` kg/kg, 198 K, 120 hPa and `ρ_d = 0.3` kg/m³, `1.02e-9 s⁻¹` at `n_r = 0` against
`1.69e-6 s⁻¹` for every number from 1e2 to 1e7 m⁻³ (which all sit on `LAMMAXR` at that mass).
So the phantom DSD under-evaporates such a slot by ~1.7e3 rather than over-driving it, and
gating the channel would make that worse: it would leave the ringing mass with no sink at
all. Ungated deliberately; contrast [`rain_selfcollection_2m`](@ref), which is a number
SOURCE at the same clamp and is gated there.

Under `options[:rain_population_source]` (default on with two-moment rain) the condensation
closure hands this
function the DIAGNOSED population `n_fb` at an n0 point ([`rain_population_number`](@ref))
instead of the carried zero, so the mass evaporates with the conductance of the drops it
stands for (the warm XZ n0 points sit 92-100 % at RH < 1; FINDINGS.md). The function is
unchanged.
"""
function invtau_rain_2m(Tk, p_hPa, rho_r, n_r, rho_d)

    dsd = rain_dsd_2m(rho_r, n_r, rho_d)
    dsd.q_r < RAIN_2M_Q_MIN && return 0.0
    rd = max(rho_d, RHO_D_MIN)
    mu_air = 1.496e-6 * Tk^1.5 / (Tk + 120.0)
    Dv = 8.794e-5 * Tk^1.81 / (p_hPa * 100.0)
    Sc = mu_air / (rd * Dv)
    arn = ISHMAEL_AR * sqrt(ISHMAEL_R0 / rd)
    vent_exp = 2.5 + (0.5 * ISHMAEL_BR)
    return 2.0 * ISHMAEL_PI * dsd.n0rr * Dv *
           ((ISHMAEL_F1R / (dsd.lamr * dsd.lamr)) +
            (ISHMAEL_F2R * sqrt(arn * rd / mu_air) * cbrt(Sc) *
             RAIN_2M_GAMMA_VENT / dsd.lamr^vent_exp))
end

"""
    rain_number_evaporation_2m(Qdot_r, rho_r, n_r)

Rain number loss to evaporation [# m⁻³ s⁻¹] (Fortran lines 1780-1785):

    Ndot = Q̇_r n_r / max(ρ_r, RHO_R_MIN)     when Q̇_r < 0
    Ndot = 0                                  otherwise

i.e. evaporation removes drops in proportion to the mass it removes, holding the mean drop
mass fixed. This is the `Δt`-free limit of the Fortran's `dum = max(-1, pre·dt/qr);
npre = dum·nr/dt`: with the `max(-1,·)` over-depletion limiter removed (it is a `Δt`-sized
cap on a rate — see the section header), `npre` reduces to `pre·nr/qr`, which is this in
density form.

Zero for `Q̇_r >= 0` because condensation ONTO existing rain grows the drops present; it
does not nucleate new ones. The warm-rain number's process source is the autoconversion term
of [`rain_autoconversion_2m`](@ref) (melting and the ice population device's warm branch add
drops through the ice back-reaction, and the rain population reconciliation adds `n_fb/τ` at
n0 points).

Exactly `0.0` at `n_r <= 0`, and the driver passes the CARRIED number here even under
`options[:rain_population_source]`: at an n0 point the evaporation acts on the diagnosed
population's MASS (through `invtau_rain_2m`), and that population's number follows the mass by
diagnosis; a loss computed on it and booked to the carried number, which holds no drops,
would only deepen the lobe the population source is refilling.
"""
@inline function rain_number_evaporation_2m(Qdot_r, rho_r, n_r)

    # `n_r <= 0` returns an exact `0.0` rather than falling through to `Qdot_r*0.0`, which
    # is `-0.0` for an evaporating column: no drops, no drops to lose, and the file's
    # convention is that an inactive rate is exactly zero.
    (Qdot_r >= 0.0 || n_r <= 0.0) && return 0.0
    return Qdot_r * n_r / max(rho_r, RHO_R_MIN)
end

"""
    droplet_growth_rate(Tk, p)

Compute the droplet growth rate factor G, which combines the effects of vapor
diffusivity and thermal conductivity on condensational growth. The growth rate
of a droplet is dr/dt = G * (S - 1) / r, where S is the saturation ratio.

# Arguments
- `Tk::Float64`: Temperature [K]
- `p::Float64`: Pressure [hPa]

# Returns
- `G`: Droplet growth rate factor [m²/s]

# References
- Pruppacher & Klett (1997) for vapor diffusivity
"""
function droplet_growth_rate(Tk::Float64, p::Float64)

    # Tk in K, p in hPa
    Dv = vapor_diffusivity(Tk, p)
    diffusivity = rho_l * Rv * Tk / (Dv * sat_pressure_liquid_buck(Tk, p) * 1.0e-2) # m^2/s
    k = thermal_conductivity(Tk)
    L_c = L_v(Tk)
    conductivity = rho_l * L_c^2 / (k * Rv * Tk^2)
    G = 1.0 / (diffusivity + conductivity)
    return G
end

"""
    rain_adjustment(mtile, colstart, colend, t)

Remove accumulated rain from the lowest model level by adjusting the rain water
variable (`mu_r`) at the surface. This represents instantaneous precipitation
removal at the end of each time step.

# Arguments
- `mtile::ModelTile`: Model tile containing prognostic and reference state variables
- `colstart::Int64`: Starting index of the column range to adjust
- `colend::Int64`: Ending index of the column range to adjust
- `t::Int64`: Current time step index
"""
function rain_adjustment(mtile::ModelTile, colstart::Int64, colend::Int64, t::Int64)

    # Remove rain from the surface
    mu_c_index = mtile.model.grid_params.vars["mu_c"]
    mu_c = view(mtile.var_np1,colstart:colend,mu_c_index)

    mu_r_index = mtile.model.grid_params.vars["mu_r"]
    mu_r = view(mtile.var_np1,colstart:colend,mu_r_index)

    mubar = ref_mu(mtile.ref_state)[1,1]
    q_c_total = inv_mu_transform(mu_c[1] + mubar) # Cloud mixing ratio
    q_r_total = inv_mu_transform(mu_r[1] + mubar) # Rain mixing ratio
    q_r = q_r_total - q_c_total # Precipitation mixing ratio

    if q_r <= 1.0e-8
        # No rain to remove
        return
    end

    # Instantaneous rain removal at the end of each time step
    mu_r[1] = mu_r[1] - (dmudq(mu_r[1], q_r_total) * q_r)

end
