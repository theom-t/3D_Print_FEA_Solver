"""Matrix-free 3D orthotropic Hex8 static PCG solver (JAX GPU + NumPy reference).

Never assembles a global sparse stiffness matrix K. Instead, applies K @ u on-the-fly
at the element quadrature level with a Jacobi diagonal preconditioner, preserving
RTX 5090 32 GB VRAM for multi-million-DOF 3D-printed parts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from print_fea.bcs.topology import MeshTopology
from print_fea.config import OrthotropicMaterial, SolverConfig
from print_fea.materials.orthotropic import local_stiffness_matrix, rotate_stiffness_z
from print_fea.solver.hex8 import compute_element_stresses, hex8_b_matrices

BackendChoice = Literal["auto", "jax", "numpy"]


@dataclass(frozen=True)
class StaticSolveResult:
    """Outputs and verification diagnostics of a linear elastic static FEA solve."""

    u_nodal: NDArray[np.float64]  # (n_nodes, 3) meters
    reaction_forces: NDArray[np.float64]  # (n_nodes, 3) newtons (on constrained DOFs)
    stress_global: NDArray[np.float64]  # (n_elems, 6) Pa
    stress_local: NDArray[np.float64]  # (n_elems, 6) Pa
    strain_energy_j: float
    pcg_iterations: int
    relative_residual: float
    force_balance_error: float
    backend_used: Literal["jax", "numpy"]


def _jax_available() -> bool:
    """Return True if JAX and jaxlib can be imported cleanly."""
    try:
        import jax  # noqa: F401

        return True
    except ImportError:
        return False


def _numpy_matvec_and_diag(
    topology: MeshTopology,
    c_local: NDArray[np.float64],
    b_gauss: NDArray[np.float64],
    det_j: float,
    chunk_size: int = 16_384,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact Jacobi diagonal diag(K) matrix-free in chunked NumPy."""
    n_nodes = topology.n_nodes
    n_elems = topology.n_elems
    diag_k = np.zeros((n_nodes, 3), dtype=np.float64)

    for start in range(0, n_elems, chunk_size):
        stop = min(start + chunk_size, n_elems)
        enodes = topology.elem_nodes[start:stop]  # (B, 8)
        theta = topology.elem_theta_z[start:stop]
        rho = topology.elem_rho[start:stop]
        c_g = rotate_stiffness_z(c_local, theta)  # (B, 6, 6)

        # diag(K_e)_m = rho_e * det_j * sum_q sum_{i,j} B_{q,i,m} C_{e,i,j} B_{q,j,m}
        # First cb = einsum('bij,qjm->bqim', c_g, b_gauss) -> (B, 8, 6, 24)
        # Then sum_{q,i} B_{q,i,m} * cb_{b,q,i,m} -> (B, 24)
        cb = np.einsum("bij,qjm->bqim", c_g, b_gauss)
        k_diag_e = (rho * det_j)[:, None] * np.einsum("qim,bqim->bm", b_gauss, cb)
        np.add.at(diag_k, enodes, k_diag_e.reshape(-1, 8, 3))

    return diag_k, b_gauss


def _numpy_apply_k(
    u: NDArray[np.float64],
    topology: MeshTopology,
    c_local: NDArray[np.float64],
    b_gauss: NDArray[np.float64],
    det_j: float,
    chunk_size: int = 16_384,
) -> NDArray[np.float64]:
    """Apply global stiffness operator K @ u matrix-free in chunked NumPy."""
    n_nodes = topology.n_nodes
    n_elems = topology.n_elems
    ku = np.zeros((n_nodes, 3), dtype=np.float64)

    for start in range(0, n_elems, chunk_size):
        stop = min(start + chunk_size, n_elems)
        enodes = topology.elem_nodes[start:stop]  # (B, 8)
        u_e = u[enodes].reshape(-1, 24)  # (B, 24)
        theta = topology.elem_theta_z[start:stop]
        rho = topology.elem_rho[start:stop]
        c_g = rotate_stiffness_z(c_local, theta)  # (B, 6, 6)

        # eps_q: (B, 8, 6) = einsum('qim,bm->bqi', b_gauss, u_e)
        eps_q = np.einsum("qim,bm->bqi", b_gauss, u_e)
        sig_q = np.einsum("bij,bqj->bqi", c_g, eps_q)
        f_e = (rho * det_j)[:, None] * np.einsum("qim,bqi->bm", b_gauss, sig_q)
        np.add.at(ku, enodes, f_e.reshape(-1, 8, 3))

    return ku


def _solve_static_numpy(
    topology: MeshTopology,
    c_local: NDArray[np.float64],
    fixed_dofs: NDArray[np.bool_],
    force_vector: NDArray[np.float64],
    config: SolverConfig,
    prescribed_u: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, float]:
    """Solve K u = f via matrix-free Jacobi-PCG in float64 NumPy."""
    dx, dy, dz = topology.voxel_size_m
    b_gauss, det_j = hex8_b_matrices(dx, dy, dz)

    diag_k, _ = _numpy_matvec_and_diag(topology, c_local, b_gauss, det_j)
    free_mask = ~fixed_dofs

    u = (
        np.where(fixed_dofs, prescribed_u, 0.0)
        if prescribed_u is not None
        else np.zeros_like(force_vector, dtype=np.float64)
    )

    # Effective RHS for free DOFs: b_free = f - K u_prescribed
    ku0 = _numpy_apply_k(u, topology, c_local, b_gauss, det_j) if prescribed_u is not None else 0.0
    r = np.where(free_mask, force_vector - ku0, 0.0)

    rhs_norm = float(np.linalg.norm(r))
    if rhs_norm <= 1e-30:
        ku_final = _numpy_apply_k(u, topology, c_local, b_gauss, det_j)
        reactions = np.where(fixed_dofs, ku_final - force_vector, 0.0)
        return u, reactions, 0, 0.0

    inv_diag = np.where(free_mask & (diag_k > 1e-30), 1.0 / np.maximum(diag_k, 1e-30), 0.0)
    z = inv_diag * r
    p = z.copy()
    rz_old = float(np.sum(r * z))

    iters = 0
    rel_res = 1.0
    for it in range(1, config.pcg_max_iter + 1):
        iters = it
        ap = _numpy_apply_k(p, topology, c_local, b_gauss, det_j)
        ap = np.where(free_mask, ap, 0.0)

        p_ap = float(np.sum(p * ap))
        if p_ap <= 1e-30:
            break

        alpha = rz_old / p_ap
        u = u + alpha * p
        r = r - alpha * ap
        rel_res = float(np.linalg.norm(r)) / rhs_norm
        if rel_res <= config.pcg_tol:
            break

        z = inv_diag * r
        rz_new = float(np.sum(r * z))
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new

    ku_final = _numpy_apply_k(u, topology, c_local, b_gauss, det_j)
    reactions = np.where(fixed_dofs, ku_final - force_vector, 0.0)
    return u, reactions, iters, rel_res


def _solve_static_jax(
    topology: MeshTopology,
    c_local: NDArray[np.float64],
    fixed_dofs: NDArray[np.bool_],
    force_vector: NDArray[np.float64],
    config: SolverConfig,
    prescribed_u: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, float]:
    """Solve K u = f via pure JAX jit/vmap/while_loop matrix-free Jacobi-PCG on GPU/CPU."""
    import jax
    import jax.numpy as jnp

    if config.precision == "float64":
        jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
        dtype = jnp.float64
    else:
        dtype = jnp.float32

    dx, dy, dz = topology.voxel_size_m
    b_gauss_np, det_j = hex8_b_matrices(dx, dy, dz)

    b_gauss = jnp.asarray(b_gauss_np, dtype=dtype)
    c_loc = jnp.asarray(c_local, dtype=dtype)
    elem_nodes = jnp.asarray(topology.elem_nodes, dtype=jnp.int32)
    elem_theta = jnp.asarray(topology.elem_theta_z, dtype=dtype)
    elem_rho = jnp.asarray(topology.elem_rho, dtype=dtype)
    fixed = jnp.asarray(fixed_dofs, dtype=jnp.bool_)
    free = ~fixed
    f_vec = jnp.asarray(force_vector, dtype=dtype)
    u_init = (
        jnp.where(fixed, jnp.asarray(prescribed_u, dtype=dtype), jnp.zeros_like(f_vec))
        if prescribed_u is not None
        else jnp.zeros_like(f_vec)
    )

    def _rotate_c_single(theta: jax.Array) -> jax.Array:
        c = jnp.cos(theta)
        s = jnp.sin(theta)
        c2 = c * c
        s2 = s * s
        cs = c * s
        t_eps = jnp.array(
            [
                [c2, s2, 0.0, 0.0, 0.0, cs],
                [s2, c2, 0.0, 0.0, 0.0, -cs],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, c, -s, 0.0],
                [0.0, 0.0, 0.0, s, c, 0.0],
                [-2.0 * cs, 2.0 * cs, 0.0, 0.0, 0.0, c2 - s2],
            ],
            dtype=dtype,
        )
        return t_eps.T @ c_loc @ t_eps

    def _elem_matvec(u_e: jax.Array, theta: jax.Array, rho: jax.Array) -> jax.Array:
        c_g = _rotate_c_single(theta)
        eps_q = jnp.einsum("qim,m->qi", b_gauss, u_e)
        sig_q = jnp.einsum("ij,qj->qi", c_g, eps_q)
        return (rho * det_j) * jnp.einsum("qim,qi->m", b_gauss, sig_q)

    def _elem_diag(theta: jax.Array, rho: jax.Array) -> jax.Array:
        c_g = _rotate_c_single(theta)
        cb = jnp.einsum("ij,qjm->qim", c_g, b_gauss)
        return (rho * det_j) * jnp.einsum("qim,qim->m", b_gauss, cb)

    vmap_matvec = jax.vmap(_elem_matvec, in_axes=(0, 0, 0))
    vmap_diag = jax.vmap(_elem_diag, in_axes=(0, 0))

    @jax.jit
    def apply_k(u_arr: jax.Array) -> jax.Array:
        u_e = u_arr[elem_nodes].reshape(-1, 24)
        f_e = vmap_matvec(u_e, elem_theta, elem_rho).reshape(-1, 8, 3)
        out: jax.Array = jnp.zeros_like(u_arr).at[elem_nodes].add(f_e)
        return out

    @jax.jit
    def run_pcg() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        k_diag_e = vmap_diag(elem_theta, elem_rho).reshape(-1, 8, 3)
        diag_k = jnp.zeros_like(f_vec).at[elem_nodes].add(k_diag_e)
        inv_diag = jnp.where(free & (diag_k > 1e-30), 1.0 / jnp.maximum(diag_k, 1e-30), 0.0)

        r0 = jnp.where(free, f_vec - apply_k(u_init), 0.0)
        rhs_norm = jnp.linalg.norm(r0)
        safe_rhs = jnp.where(rhs_norm > 1e-30, rhs_norm, 1.0)
        z0 = inv_diag * r0
        rz0 = jnp.sum(r0 * z0)

        init_state = (u_init, r0, z0, rz0, jnp.int32(0), rhs_norm / safe_rhs)

        def cond_fn(
            state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> jax.Array:
            _, _, _, rz, it, rel_res = state
            keep_going: jax.Array = (
                (it < config.pcg_max_iter)
                & (rel_res > config.pcg_tol)
                & (rhs_norm > 1e-30)
                & (rz > 1e-30)
            )
            return keep_going

        def body_fn(
            state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            u_cur, r_cur, p_cur, rz_cur, it, _ = state
            ap = jnp.where(free, apply_k(p_cur), 0.0)
            p_ap = jnp.sum(p_cur * ap)
            alpha = jnp.where(p_ap > 1e-30, rz_cur / jnp.maximum(p_ap, 1e-30), 0.0)
            u_next = u_cur + alpha * p_cur
            r_next = r_cur - alpha * ap
            rel_next = jnp.linalg.norm(r_next) / safe_rhs
            z_next = inv_diag * r_next
            rz_next = jnp.sum(r_next * z_next)
            beta = jnp.where(rz_cur > 1e-30, rz_next / jnp.maximum(rz_cur, 1e-30), 0.0)
            p_next = z_next + beta * p_cur
            return (u_next, r_next, p_next, rz_next, it + 1, rel_next)

        u_sol, _, _, _, it_final, rel_final = jax.lax.while_loop(cond_fn, body_fn, init_state)
        reactions = jnp.where(fixed, apply_k(u_sol) - f_vec, 0.0)
        return u_sol, reactions, it_final, rel_final

    u_j, react_j, it_j, rel_j = run_pcg()
    return (
        np.asarray(u_j, dtype=np.float64),
        np.asarray(react_j, dtype=np.float64),
        int(it_j),
        float(rel_j),
    )


def solve_static(
    topology: MeshTopology,
    material: OrthotropicMaterial,
    fixed_dofs: NDArray[np.bool_],
    force_vector: NDArray[np.float64],
    config: SolverConfig | None = None,
    *,
    prescribed_u: NDArray[np.float64] | None = None,
    backend: BackendChoice = "auto",
) -> StaticSolveResult:
    """Solve linear elastic 3D orthotropic static FEA problem K u = f.

    Args:
        topology: Compact active Hex8 MeshTopology.
        material: 3D orthotropic linear elastic material card.
        fixed_dofs: Boolean Dirichlet mask of shape (n_nodes, 3).
        force_vector: Applied external nodal forces of shape (n_nodes, 3) in N.
        config: SolverConfig (precision, PCG tolerance, max iterations).
        prescribed_u: Optional non-zero Dirichlet displacements (n_nodes, 3) in m.
        backend: `"auto"` (prefers JAX if available), `"jax"`, or `"numpy"`.

    Returns:
        StaticSolveResult containing displacements, reactions, stresses, and diagnostics.
    """
    cfg = config if config is not None else SolverConfig()
    if fixed_dofs.shape != (topology.n_nodes, 3):
        raise ValueError(f"fixed_dofs must have shape ({topology.n_nodes}, 3).")
    if force_vector.shape != (topology.n_nodes, 3):
        raise ValueError(f"force_vector must have shape ({topology.n_nodes}, 3).")
    if not np.any(fixed_dofs):
        raise ValueError("At least one Dirichlet DOF must be constrained to prevent rigid motion.")

    chosen: Literal["jax", "numpy"]
    if backend == "jax":
        if not _jax_available():
            raise RuntimeError("JAX backend explicitly requested, but JAX is unavailable.")
        chosen = "jax"
    elif backend == "numpy":
        chosen = "numpy"
    else:
        chosen = "jax" if _jax_available() else "numpy"

    c_local = local_stiffness_matrix(material)
    if chosen == "jax":
        u_sol, reactions, iters, rel_res = _solve_static_jax(
            topology, c_local, fixed_dofs, force_vector, cfg, prescribed_u=prescribed_u
        )
    else:
        u_sol, reactions, iters, rel_res = _solve_static_numpy(
            topology, c_local, fixed_dofs, force_vector, cfg, prescribed_u=prescribed_u
        )

    stress_g, stress_l = compute_element_stresses(topology, u_sol, c_local)

    # Strain energy U = 0.5 * u^T (f_ext + R_react)
    total_nodal_f = force_vector + reactions
    strain_energy = 0.5 * float(np.sum(u_sol * total_nodal_f))

    # Global force equilibrium error: |sum(R) + sum(F_applied)| / max(|sum(F)|, |sum(R)|)
    sum_f = np.sum(force_vector, axis=0)
    sum_r = np.sum(reactions, axis=0)
    denom = max(float(np.linalg.norm(sum_f)), float(np.linalg.norm(sum_r)), 1e-30)
    force_balance_err = float(np.linalg.norm(sum_f + sum_r)) / denom

    return StaticSolveResult(
        u_nodal=u_sol,
        reaction_forces=reactions,
        stress_global=stress_g,
        stress_local=stress_l,
        strain_energy_j=strain_energy,
        pcg_iterations=iters,
        relative_residual=rel_res,
        force_balance_error=force_balance_err,
        backend_used=chosen,
    )
