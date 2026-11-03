"""
Common setup for transport-matrix Jacobian computation.

Included by `create_matrix.jl` and `test_linearity.jl`.  After including this
file the caller has access to:

  grid, idx, Nidx, wet3D, Nx′, Ny′, Nz′,
  jac_prep, jac_buffer, sparse_forward_backend,
  ADcvec, GADcvec, ADc_buf, GADc_buf,
  mytendency!, matrices_dir, matrix_plots_dir,
  parentmodel, model_config, outputdir, year, month
"""

@info "Loading packages and functions"
flush(stdout); flush(stderr)

using Oceananigans

# Matrix build always runs on the CPU: sparsity detection and graph colouring
# cannot be performed on the GPU.
arch = CPU()
arch_str = "CPU"
@info "Using $arch architecture"
flush(stdout); flush(stderr)

using Oceananigans.TurbulenceClosures
using Oceananigans.TurbulenceClosures: AdvectiveFormulation, DiffusiveFormulation
using Oceananigans.Models.HydrostaticFreeSurfaceModels
using Oceananigans.Models.HydrostaticFreeSurfaceModels: hydrostatic_free_surface_tracer_tendency,
    update_zstar_scaling!
using Oceananigans.ImmersedBoundaries: mask_immersed_field!
using Oceananigans.Architectures: CPU
using Oceananigans.BoundaryConditions: FPivotZipperBoundaryCondition, FieldBoundaryConditions,
    fill_halo_regions!
using Oceananigans.Grids: znode
using Oceananigans.Utils: get_active_cells_map
using Oceananigans.Utils: KernelParameters, launch!
using Oceananigans.AbstractOperations: volume
using Oceananigans.Fields: immersed_boundary_condition
using Oceananigans.BuoyancyFormulations: SeawaterBuoyancy, LinearEquationOfState
using Oceananigans.Units: minute, minutes, hour, hours, day, days, second, seconds
year = years = 365.25days
month = months = year / 12

using Adapt: adapt
using Statistics
using LinearAlgebra
using SparseArrays
using YAXArrays
using DimensionalData
using NCDatasets
using NetCDF
using TOML
using JLD2
using Printf
using CairoMakie
using KernelAbstractions: @kernel, @index
using DifferentiationInterface
using DifferentiationInterface: Cache, jacobian_sparsity_with_contexts
using SparseConnectivityTracer
using ADTypes: KnownJacobianSparsityDetector
using ForwardDiff: ForwardDiff
using SparseMatrixColorings

################################################################################
# Configuration
################################################################################

include("shared_functions.jl")

(; parentmodel, experiment_dir, monthly_dir, yearly_dir, mld_monthly_dir, mld_yearly_dir, outputdir, Δt_seconds) = load_project_config()
Δt = Δt_seconds * second

(; VELOCITY_SOURCE, W_FORMULATION, ADVECTION_SCHEME, TIMESTEPPER) = parse_config_env()
GM_REDI_STR = lowercase(require_env("GM_REDI"))
GM_REDI_STR == "yes" && (GM_REDI_STR = "diff")  # backward compat
GM_REDI_STR in ("no", "diff", "adv", "redi") ||
    error("GM_REDI must be one of no | diff | adv | redi (got: $GM_REDI_STR)")
GM_REDI = GM_REDI_STR in ("diff", "adv", "redi")   # any isopycnal (Redi) closure enabled
GM_ADVECTIVE = GM_REDI_STR == "adv"                # GM skew as explicit bolus velocity
GM_REDI_ONLY = GM_REDI_STR == "redi"               # Redi diffusion only (κ_skew=0)
# Guard against double-counting the GM bolus transport (mirrors setup_model.jl):
# totaltransport already carries the parent-model GM eddy advection, so an online
# GM skew term (κ_skew≠0, i.e. GM_REDI=diff|adv) would advect by the bolus twice.
if VELOCITY_SOURCE == "totaltransport" && GM_REDI_STR in ("diff", "adv")
    error(
        "Double-counting GM: VELOCITY_SOURCE=totaltransport already includes the " *
            "GM bolus transport, but GM_REDI=$GM_REDI_STR adds online GM eddy advection " *
            "(κ_skew≠0). Use GM_REDI=redi (Redi diffusion only) with totaltransport, " *
            "or pair GM_REDI=diff|adv with VELOCITY_SOURCE=cgridtransports.",
    )
end
MONTHLY_KAPPAV = lowercase(require_env("MONTHLY_KAPPAV")) == "yes"
TRAF_OPTION_A = lowercase(require_env("TRAF")) == "yes" &&
    require_env("TRAF_TM_SOURCE") == "M_traf"
TRAF_OPTION_A && @info "TRAF Option A: flipping yearly velocity signs for autodiff rebuild"
model_config = require_env("MODEL_CONFIG")

@info "Run configuration"
@info "- PARENT_MODEL     = $parentmodel"
@info "- VELOCITY_SOURCE  = $VELOCITY_SOURCE"
@info "- W_FORMULATION    = $W_FORMULATION"
@info "- ADVECTION_SCHEME = $ADVECTION_SCHEME"
@info "- TIMESTEPPER      = $TIMESTEPPER"
@info "- GM_REDI          = $GM_REDI (GM_REDI_STR=$GM_REDI_STR)"
@info "- MONTHLY_KAPPAV   = $MONTHLY_KAPPAV"
@info "- model_config     = $model_config"
flush(stdout); flush(stderr)
matrices_dir = joinpath(outputdir, "TM", model_config)
matrix_plots_dir = joinpath(matrices_dir, "plots")
const_dir = joinpath(matrices_dir, "const")
const_plots_dir = joinpath(const_dir, "plots")
mkpath(matrices_dir)
mkpath(matrix_plots_dir)
mkpath(const_dir)
mkpath(const_plots_dir)
@show outputdir
@show matrices_dir
flush(stdout); flush(stderr)

################################################################################
# Load grid
################################################################################

@info "Reconstructing grid (loading data from JLD2)"
flush(stdout); flush(stderr)
grid_file = joinpath(experiment_dir, "grid.jld2")
grid = load_tripolar_grid(grid_file, arch)
@show grid

Nx, Ny, Nz = size(grid)
@info "Grid loaded: Nx=$Nx, Ny=$Ny, Nz=$Nz"
flush(stdout); flush(stderr)

################################################################################
# Load time-averaged (constant) velocity fields
################################################################################

@info "Loading time-averaged (yearly) velocity and η fields"
flush(stdout); flush(stderr)

vs_prefix = VELOCITY_SOURCE == "totaltransport" ? "total_transport" : "mass_transport"
u_constant_file = joinpath(yearly_dir, "u_from_$(vs_prefix)_yearly.jld2")
v_constant_file = joinpath(yearly_dir, "v_from_$(vs_prefix)_yearly.jld2")
@info """Loading yearly velocities from $(vs_prefix) files:
- $(u_constant_file)
- $(v_constant_file)
"""
η_constant_file = joinpath(yearly_dir, "eta_yearly.jld2")
flush(stdout); flush(stderr)

# Re-use the same boundary conditions as create_velocities.jl
ubcs = FieldBoundaryConditions(grid, (Face(), Center(), Center()); north = FPivotZipperBoundaryCondition(-1))
vbcs = FieldBoundaryConditions(grid, (Center(), Face(), Center()); north = FPivotZipperBoundaryCondition(-1))

u_constant = XFaceField(grid; boundary_conditions = ubcs)
set!(u_constant, load(u_constant_file, "u"))
fill_halo_regions!(u_constant)
TRAF_OPTION_A && (parent(u_constant) .*= -1)
@show u_constant

v_constant = YFaceField(grid; boundary_conditions = vbcs)
set!(v_constant, load(v_constant_file, "v"))
fill_halo_regions!(v_constant)
TRAF_OPTION_A && (parent(v_constant) .*= -1)
@show v_constant

η_constant = Field{Center, Center, Nothing}(grid)
set!(η_constant, load(η_constant_file, "η"))
fill_halo_regions!(η_constant)
@show η_constant

@info "Constant velocities and η loaded"
flush(stdout); flush(stderr)

if GM_REDI
    @info "Loading yearly T and S fields for GM-Redi buoyancy"
    flush(stdout); flush(stderr)
    T_constant_file = joinpath(yearly_dir, "temp_yearly.jld2")
    S_constant_file = joinpath(yearly_dir, "salt_yearly.jld2")
    T_constant = CenterField(grid)
    set!(T_constant, load(T_constant_file, "T"))
    fill_halo_regions!(T_constant)
    S_constant = CenterField(grid)
    set!(S_constant, load(S_constant_file, "S"))
    fill_halo_regions!(S_constant)
    @show T_constant
    @show S_constant
end

################################################################################
# Prescribed velocities and free surface
################################################################################

if W_FORMULATION == "wprescribed"
    w_constant_file = joinpath(yearly_dir, "w_from_$(vs_prefix)_yearly.jld2")
    @info "Using prescribed w field from: $w_constant_file"
    flush(stdout); flush(stderr)
    wbcs = FieldBoundaryConditions(grid, (Center(), Center(), Face()); north = FPivotZipperBoundaryCondition(1))
    w_constant = ZFaceField(grid; boundary_conditions = wbcs)
    set!(w_constant, load(w_constant_file, "w"))
    fill_halo_regions!(w_constant)
    TRAF_OPTION_A && (parent(w_constant) .*= -1)
    @show w_constant
    velocities = PrescribedVelocityFields(u = u_constant, v = v_constant, w = w_constant)
elseif W_FORMULATION == "wdiagnosed"
    @info "Prescribing u, v (constant); diagnosing w via continuity"
    flush(stdout); flush(stderr)
    velocities = PrescribedVelocityFields(u = u_constant, v = v_constant, formulation = DiagnosticVerticalVelocity())
end
free_surface = PrescribedFreeSurface(displacement = η_constant)

################################################################################
# Closures (explicit only — required for Jacobian via ForwardDiff)
################################################################################

@info "Creating closures"
flush(stdout); flush(stderr)

# Diffusivity parameters (m²/s) — resolution-scaled, set per model in
# model_configs/*.sh (see README); κH also drives the GM-Redi isopycnal κ.
(; κH, κVML, κVBG) = parse_kappa_env()
@info "- κH = $κH, κVML = $κVML, κVBG = $κVBG"

# TODO: replace with monthly MLD (time-dependent κ) once implemented
mld_file = joinpath(mld_yearly_dir, "mld_yearly.nc")
@info "Loading MLD (yearly) for matrix κV from: $mld_file"
flush(stdout); flush(stderr)
mld_ds = open_dataset(mld_file)
mld_data = on_architecture(arch, -replace(readcubedata(mld_ds.mld).data, NaN => 0.0))
z_center = znodes(grid, Center(), Center(), Center())
is_mld = reshape(z_center, 1, 1, Nz) .> mld_data
κVField = CenterField(grid)
set!(κVField, κVML * is_mld + κVBG * .!is_mld)
@show κVField

if GM_REDI
    # No HorizontalScalarDiffusivity — isopycnal κ_symmetric in GM-Redi handles horizontal mixing
    explicit_vertical_diffusion = VerticalScalarDiffusivity(
        ExplicitTimeDiscretization();
        κ = (; T = 0.0, S = 0.0, ADc = κVField)
    )
    gm_formulation = GM_ADVECTIVE ? AdvectiveFormulation() : DiffusiveFormulation()
    # AdvectiveFormulation requires scalar κ_skew (Oceananigans limitation);
    # this is fine since T/S have tracer_advection=nothing and are prescribed.
    # GM_REDI_ONLY zeroes κ_skew → pure Redi isopycnal diffusion, no online GM eddy
    # advection (the bolus transport comes from VELOCITY_SOURCE=totaltransport).
    gm_κ_skew = if GM_ADVECTIVE
        κH
    elseif GM_REDI_ONLY
        (; T = 0.0, S = 0.0, ADc = 0.0)
    else
        (; T = 0.0, S = 0.0, ADc = κH)
    end
    gm_κ_symmetric = GM_ADVECTIVE ? κH : (; T = 0.0, S = 0.0, ADc = κH)
    # ExplicitTimeDiscretization is REQUIRED here: IsopycnalSkewSymmetricDiffusivity
    # defaults to VerticallyImplicitTimeDiscretization, under which the vertical
    # (K33) component of the Redi flux is dropped from the EXPLICIT tendency
    # (`explicit_κ_∂z_c` returns zero) and handled by the implicit tridiagonal solver
    # instead. The TM is built from the explicit tendency, so with the default the
    # vertical isopycnal-diffusion term is silently missing from M — same reason the
    # vertical scalar diffusion above is forced explicit.
    gm_redi = IsopycnalSkewSymmetricDiffusivity(
        ExplicitTimeDiscretization();
        skew_flux_formulation = gm_formulation,
        κ_skew = gm_κ_skew,
        κ_symmetric = gm_κ_symmetric,
    )
    explicit_closure = (explicit_vertical_diffusion, gm_redi)
    @info "Closures: vertical + $(GM_REDI_ONLY ? "Redi-only (κ_skew=0)" : "GM-Redi ($gm_formulation)") — no horizontal scalar diffusion"
else
    explicit_vertical_diffusion = VerticalScalarDiffusivity(ExplicitTimeDiscretization(); κ = κVField)
    horizontal_diffusion = HorizontalScalarDiffusivity(κ = κH)
    explicit_closure = (horizontal_diffusion, explicit_vertical_diffusion)
end

@info "Closures created"
flush(stdout); flush(stderr)

################################################################################
# Jacobian model
################################################################################

@info "Building Jacobian model"
flush(stdout); flush(stderr)

age_parameters = (;
    relaxation_timescale = 3Δt,
    source_rate = 1.0,
)

@inline linear_source_sink(i, j, k, grid, clock, fields, params) = ifelse(k ≥ grid.Nz, -fields.ADc[i, j, k] / params.relaxation_timescale, 0.0)

linear_dynamics = Forcing(linear_source_sink; parameters = age_parameters, discrete_form = true)
linear_forcing = (; ADc = linear_dynamics)

ADc0 = CenterField(grid)

# The transport matrix is the traced Jacobian of the *explicit* tendency. With
# VERT_IMPLICIT_ADV=yes the explicit tendency only carries the CFL-capped wᵉ (the
# wⁱ remainder lives in the implicit tridiagonal step), so tracing it would give
# the wrong operator. Build the TM explicitly and let NK reuse it as the
# preconditioner (env_defaults.sh strips the _VIA tag into TM_MODEL_CONFIG).
lowercase(get(ENV, "VERT_IMPLICIT_ADV", "no")) == "no" || error(
    "VERT_IMPLICIT_ADV=yes is not supported for transport-matrix builds: the " *
        "traced Jacobian of the explicit tendency would omit the implicit vertical " *
        "advection. Build the matrix with VERT_IMPLICIT_ADV=no (same other settings) " *
        "and run NK with VERT_IMPLICIT_ADV=yes — TM_MODEL_CONFIG then points at the " *
        "explicit TM automatically. See docs/timestep_multiplier_VertImpAdv.md."
)

if GM_REDI
    tracers = (; ADc = ADc0, T = T_constant, S = S_constant)
    tracer_advection = (; ADc = advection_from_scheme(ADVECTION_SCHEME), T = nothing, S = nothing)
    buoyancy = SeawaterBuoyancy(equation_of_state = LinearEquationOfState())
    buoyancy_kw = (; buoyancy)
else
    tracers = (; ADc = ADc0)
    tracer_advection = advection_from_scheme(ADVECTION_SCHEME)
    buoyancy_kw = (;)
end

jacobian_model_kwargs = (
    timestepper = timestepper_from_string(TIMESTEPPER),
    tracer_advection = tracer_advection,
    velocities = velocities,
    free_surface = free_surface,
    tracers = tracers,
    closure = explicit_closure,
    forcing = linear_forcing,
)

jacobian_model = HydrostaticFreeSurfaceModel(grid; jacobian_model_kwargs..., buoyancy_kw...)

################################################################################
# Initialise model state (update zstar and halo regions)
################################################################################

@info "Initialising model state (zstar scaling from constant η)"
flush(stdout); flush(stderr)

if GM_REDI
    set!(jacobian_model.tracers.T, T_constant)
    set!(jacobian_model.tracers.S, S_constant)
end

update_zstar_scaling!(grid, η_constant)
fill_halo_regions!(jacobian_model.tracers.ADc)

@info "Model state initialised"
flush(stdout); flush(stderr)

################################################################################
# Autodiff setup
################################################################################

@info "Setting up autodiff for Jacobian computation"
flush(stdout); flush(stderr)

@warn "Adding newton_div method to allow sparsity tracer to pass through WENO"
autodifftypes = Union{SparseConnectivityTracer.AbstractTracer, SparseConnectivityTracer.Dual, ForwardDiff.Dual}
@inline Oceananigans.Utils.newton_div(::Type{FT}, a::FT, b::FT) where {FT <: autodifftypes} = a / b
@inline Oceananigans.Utils.newton_div(::Type{FT}, a, b::FT) where {FT <: autodifftypes} = a / b
@inline Oceananigans.Utils.newton_div(::Type{FT}, a::FT, b) where {FT <: autodifftypes} = a / b
@inline Oceananigans.Utils.newton_div(inv_FT, a::FT, b::FT) where {FT <: autodifftypes} = a / b
@inline Oceananigans.Utils.newton_div(inv_FT, a, b::FT) where {FT <: autodifftypes} = a / b
@inline Oceananigans.Utils.newton_div(inv_FT, a::FT, b) where {FT <: autodifftypes} = a / b

Nx′, Ny′, Nz′ = size(ADc0)
N′ = Nx′ * Ny′ * Nz′
(; wet3D, idx, Nidx) = compute_wet_mask(grid)
@info "Number of wet cells: Nidx = $Nidx"
flush(stdout); flush(stderr)

kernel_parameters = KernelParameters(1:Nx′, 1:Ny′, 1:Nz′)
# Oceananigans ≥ 0.117: the whole-interior active map is `Val(:xyz)` (was
# `Val(:interior)`), and `launch!` takes the map *as the workspec* instead of an
# `active_cells_map` keyword. `nothing` (ACTIVE_CELLS_MAP=no) falls back to the
# full-interior KernelParameters.
active_cells_map = get_active_cells_map(grid, Val(:xyz))
tendency_workspec = isnothing(active_cells_map) ? kernel_parameters : active_cells_map
@info "Tendency launch workspec: $(isnothing(active_cells_map) ? "KernelParameters (no active cells map)" : "active cells map ($(length(active_cells_map)) cells)")"

function mytendency!(GADcvec, ADcvec, ADc_field, GADc_field)
    # Fill the field's interior directly from the vector
    interior(ADc_field) .= 0
    for (n, ijk) in enumerate(idx)
        interior(ADc_field)[ijk] = ADcvec[n]
    end
    fill_halo_regions!(ADc_field)

    c_advection = jacobian_model.advection[:ADc]
    c_forcing = jacobian_model.forcing[:ADc]
    c_immersed_bc = immersed_boundary_condition(jacobian_model.tracers[:ADc])

    # Build tracers NamedTuple: must include T/S for GM-Redi buoyancy gradient computation
    if GM_REDI
        tracers_for_tendency = (; ADc = ADc_field, T = jacobian_model.tracers.T, S = jacobian_model.tracers.S)
    else
        tracers_for_tendency = (; ADc = ADc_field)
    end

    iADc = findfirst(==(:ADc), keys(tracers_for_tendency))
    args = tuple(
        Val(iADc),
        Val(:ADc),
        c_advection,
        jacobian_model.closure,
        c_immersed_bc,
        jacobian_model.buoyancy,
        jacobian_model.biogeochemistry,
        jacobian_model.transport_velocities,
        jacobian_model.free_surface,
        tracers_for_tendency,
        jacobian_model.closure_fields,
        jacobian_model.auxiliary_fields,
        jacobian_model.clock,
        c_forcing,
    )

    launch!(
        CPU(), grid, tendency_workspec,
        compute_hydrostatic_free_surface_GADc!,
        GADc_field, grid, args,
    )

    # Fill output vector with interior wet values
    GADcvec .= view(interior(GADc_field), idx)
    return GADcvec
end

# Preallocate field buffers for Cache
ADc_buf = CenterField(grid)
GADc_buf = CenterField(grid)

@info "Benchmarking tendency function"
flush(stdout); flush(stderr)
ADcvec = ones(Nidx)
GADcvec = similar(ADcvec)
mytendency!(GADcvec, ADcvec, ADc_buf, GADc_buf)
@time "Tendency evaluation" mytendency!(GADcvec, ADcvec, ADc_buf, GADc_buf)

# Step 1: Detect sparsity pattern (expensive tracing pass)
@info "Detecting sparsity pattern..."
flush(stdout); flush(stderr)
@time "Detect sparsity" S = jacobian_sparsity_with_contexts(
    mytendency!, GADcvec, TracerSparsityDetector(; gradient_pattern_type = Set{UInt}), ADcvec,
    Cache(ADc_buf), Cache(GADc_buf),
)

# No symmetrization — coloring matches the raw Jacobian pattern.
# Structural symmetry for Pardiso is enforced downstream on Q_precond.
@info "Sparsity: nnz(S) = $(nnz(S))"
flush(stdout); flush(stderr)

# Step 2: Prepare Jacobian with known sparsity pattern
sparse_forward_backend = AutoSparse(
    AutoForwardDiff();
    sparsity_detector = KnownJacobianSparsityDetector(S),
    coloring_algorithm = GreedyColoringAlgorithm(),
)

@info "Preparing Jacobian..."
flush(stdout); flush(stderr)
@time "Prepare Jacobian" jac_prep = prepare_jacobian(
    mytendency!, GADcvec, sparse_forward_backend, ADcvec,
    Cache(ADc_buf), Cache(GADc_buf),
)
S_final = sparsity_pattern(jac_prep)
@info "Sparsity pattern: $(size(S_final, 1))×$(size(S_final, 2)), nnz=$(nnz(S_final)), $(maximum(column_colors(jac_prep))) colors"
flush(stdout); flush(stderr)
jac_buffer = similar(S_final, eltype(ADcvec))
