"""
Probe: can MKL Pardiso save a factorization in one process and reuse it in another?

MKL exports `pardiso_handle_store` / `pardiso_handle_restore` (and `_64` variants), which
dump/reload the internal solver handle `pt` to `<dir>/handle.pds`. Pardiso.jl does not
wrap them, so this test `ccall`s them directly on the `pt` of an `MKLPardisoSolver`.

Matrix: the saved NK lump-and-spray preconditioner matrix `Q.jld2` (+ test RHS) written
by `src/benchmark_offline_factor.jl` into `OFFLINE_BENCH_DIR`, so the numbers compare
directly with the MUMPS JOB=7/8 rows in docs/offline_factorization.md.

Phases (PARDISO_STORE_PHASE), run as two separate Julia processes by the PBS wrapper:
  factor – analyse + factorize Q, solve in-process (reference), store the handle.
  reuse  – fresh process: restore the handle, solve (phase 33 only), check the residual
           ‖Q u − b‖/‖b‖ < 1e-8 and agreement with the in-process reference solution.

Environment variables:
  OFFLINE_BENCH_DIR   – directory holding Q.jld2 and test_rhs_ref.jld2
  PARDISO_STORE_PHASE – factor | reuse
  PARDISO_NPROCS      – MKL Pardiso threads (default: PBS_NCPUS)
"""

import Pardiso
using SparseArrays
using LinearAlgebra
using JLD2
using Printf
using Libdl

const libmkl_rt = Pardiso.MKL_jll.libmkl_rt
const MklInt = Pardiso.MklInt
const store_sym = MklInt == Int64 ? :pardiso_handle_store_64 : :pardiso_handle_store
const restore_sym = MklInt == Int64 ? :pardiso_handle_restore_64 : :pardiso_handle_restore
# Resolve to function pointers (ccall needs a constant expression or a Ptr).
const mkl_handle = Libdl.dlopen(libmkl_rt)
const store_ptr = Libdl.dlsym(mkl_handle, store_sym)
const restore_ptr = Libdl.dlsym(mkl_handle, restore_sym)

bench_dir = ENV["OFFLINE_BENCH_DIR"]
phase = ENV["PARDISO_STORE_PHASE"]
(phase ∈ ("factor", "reuse")) || error("PARDISO_STORE_PHASE must be factor|reuse (got: $phase)")
nprocs = parse(Int, get(ENV, "PARDISO_NPROCS", ENV["PBS_NCPUS"]))

handle_dir = joinpath(bench_dir, "factor_Pardiso")
ref_file = joinpath(handle_dir, "u_inprocess.jld2")
mkpath(handle_dir)

gb(x) = x / 1024.0^3

@info "Pardiso handle store/restore probe" phase bench_dir handle_dir nprocs MklInt store_sym restore_sym
flush(stdout); flush(stderr)

Q = load(joinpath(bench_dir, "Q.jld2"), "Q")
b = load(joinpath(bench_dir, "test_rhs_ref.jld2"), "b")
@info "Loaded Q: $(size(Q, 1))×$(size(Q, 2)), nnz=$(nnz(Q))"

# Same solver setup as the in-job NK path (LinearSolve's PardisoJL with vendor = :MKL):
# structurally symmetric type when the pattern allows, and CSC passed as CSR with the
# transposed-solve flag (iparm[12] = 2). Both phases must build the solver identically:
# the stored handle does not carry mtype/iparm, the caller passes them at every call.
function make_solver(Q, nprocs)
    ps = Pardiso.MKLPardisoSolver()
    mtype = Pardiso.isstructurallysymmetric(Q) ? Pardiso.REAL_SYM : Pardiso.REAL_NONSYM
    Pardiso.set_matrixtype!(ps, mtype)
    Pardiso.pardisoinit(ps)
    Pardiso.set_nprocs!(ps, nprocs)
    Pardiso.set_iparm!(ps, 12, 2)
    return ps, mtype
end

ps, mtype = make_solver(Q, nprocs)
@info "Pardiso matrix type: $mtype"
A = Pardiso.get_matrix(ps, Q, :N)
u = similar(b)
err = Ref{MklInt}(0)

if phase == "factor"
    Pardiso.set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
    t_fact = @elapsed Pardiso.pardiso(ps, u, A, b)
    @info @sprintf(
        "factorize: %.2f s, factor nnz (iparm[18]) = %d, Pardiso peak (iparm[15]+[16]+[17] KB) = %d + %d + %d, maxrss %.2f GB",
        t_fact, Pardiso.get_iparm(ps, 18), Pardiso.get_iparm(ps, 15), Pardiso.get_iparm(ps, 16),
        Pardiso.get_iparm(ps, 17), gb(Sys.maxrss()),
    )

    Pardiso.set_phase!(ps, Pardiso.SOLVE_ITERATIVE_REFINE)
    t_solve = @elapsed Pardiso.pardiso(ps, u, A, b)
    residual = norm(Q * u - b) / norm(b)
    @info @sprintf("in-process solve: %.3f s, residual %.3e", t_solve, residual)

    t_store = @elapsed ccall(
        store_ptr, Cvoid, (Ptr{Int}, Cstring, Ptr{MklInt}), ps.pt, handle_dir, err,
    )
    err[] == 0 || error("pardiso_handle_store failed with error $(err[])")
    handle_file = joinpath(handle_dir, "handle.pds")
    isfile(handle_file) || error("pardiso_handle_store returned 0 but $handle_file does not exist")
    @info @sprintf("store: %.2f s, handle.pds = %.3f GB", t_store, gb(filesize(handle_file)))
    jldsave(ref_file; u)
else
    t_restore = @elapsed ccall(
        restore_ptr, Cvoid, (Ptr{Int}, Cstring, Ptr{MklInt}), ps.pt, handle_dir, err,
    )
    err[] == 0 || error("pardiso_handle_restore failed with error $(err[])")
    @info @sprintf("restore: %.2f s, maxrss %.2f GB", t_restore, gb(Sys.maxrss()))

    Pardiso.set_phase!(ps, Pardiso.SOLVE_ITERATIVE_REFINE)
    t_solve1 = @elapsed Pardiso.pardiso(ps, u, A, b)
    t_solve2 = @elapsed Pardiso.pardiso(ps, u, A, b)
    residual = norm(Q * u - b) / norm(b)
    u_ref = load(ref_file, "u")
    rel_diff = norm(u - u_ref) / norm(u_ref)
    @info @sprintf(
        "restored solve: first %.3f s, second %.3f s, residual %.3e, rel-diff vs in-process %.3e, maxrss %.2f GB",
        t_solve1, t_solve2, residual, rel_diff, gb(Sys.maxrss()),
    )
    residual < 1.0e-8 || error(@sprintf("GATE FAILED: restored-factor residual %.3e ≥ 1e-8", residual))
    @info "GATE PASSED: a Pardiso factor stored in one process solves correctly after restore in another"
end

@info "test_pardiso_handle_store.jl ($phase) complete"
flush(stdout); flush(stderr)
