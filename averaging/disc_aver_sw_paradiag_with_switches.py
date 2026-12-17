from firedrake import *
from firedrake.petsc import PETSc
from pyop2.mpi import MPI
import asQ
import numpy as np
import os
print = PETSc.Sys.Print

#get command arguments
import argparse
parser = argparse.ArgumentParser(description='Williamson 5 testcase for averaged propagator using D (thickness) as the pressure variable.')
parser.add_argument('--ref_level', type=int, default=3, help='Refinement level of icosahedral grid. Default 3.')
parser.add_argument('--tmax', type=float, default=360, help='Final time in hours. Default 24x15=360.')
parser.add_argument('--dumpt', type=float, default=24, help='Dump time in hours. Default 6.')
parser.add_argument('--checkt', type=float, default=6, help='Create checkpointing file every checkt hours. Default 6.')
parser.add_argument('--dt', type=float, default=0.5, help='Timestep in hours. Default 3.')
parser.add_argument('--ns', type=int, default=4, help='Number of s steps in exponential approximation for average')
parser.add_argument('--nt', type=int, default=4, help='Number of t steps in exponential approximation for time propagator')
parser.add_argument('--alpha', type=float, default=1, help='Averaging window width as a multiple of dt. Default 1.')
parser.add_argument('--filename', type=str, default='w2', help='filename for pvd')
parser.add_argument('--check', action="store_true", help='print out some information about frequency resolution and exit')
parser.add_argument('--advection', action="store_true", help='include mean flow advection in L.')
parser.add_argument('--dynamic_ubar', action="store_true", help='Use un as ubar.')
parser.add_argument('--vector_invariant', action="store_true", help='use vector invariant form.')
parser.add_argument('--eta', action="store_true", help='use eta instead of D.')
parser.add_argument('--linear', action='store_true', help='Just solve the linearpropagator at each step (as if N=0).')
parser.add_argument('--linear_velocity', action='store_true', help='Drop the velocity advection from N.')
parser.add_argument('--linear_height', action='store_true', help='Drop the height advection from N.')
parser.add_argument('--timestepping', type=str, default='rk4', choices=['rk4', 'heuns'], help='Choose a time steeping method. Default heuns.')
parser.add_argument('--pickup', action='store_true', help='Pickup the result from the checkpoint.')
parser.add_argument('--nslices', type=int, default=2, help='Number of time-slices per time-window.')
parser.add_argument('--alphap', type=float, default=0.0001, help='Circulant coefficient.')
parser.add_argument('--paradiag_dt', action="store_true", help='Use paradiag for propagate solve')
parser.add_argument('--paradiag_fs', action="store_true", help='Use paradiag for forward scatter')
parser.add_argument('--paradiag_n', action="store_true", help='Use paradiag for nonlinear operator')
parser.add_argument('--paradiag_backward_n', action="store_true", help='Use paradiag for nonlinear operator using W from backward propagation')
parser.add_argument('--paradiag_nf', action="store_true", help='Use paradiag for nonlinear operator and forward in serial by flipping')
parser.add_argument('--paradiag_X', action="store_true", help='Use paradiag for backward gather')
parser.add_argument('--paradiag_X_halo', action='store_true', help='Use ParaDiag backward gather with backward-W halo-local RHS')
parser.add_argument('--paradiag_X_shift', action='store_true', help='Use shifted ParaDiag X gather including X_0')
parser.add_argument('--constant_jacobian', action="store_true", help='Use constant_jacobian option for faster calculation')
parser.add_argument('--ksp_atol_s', type=float, default=1e-8, help='ksp_atol for serial ns solves')
parser.add_argument('--ksp_rtol_s', type=float, default=1e-8, help='ksp_rtol for serial ns solves')
parser.add_argument('--ksp_atol_t', type=float, default=1e-8, help='ksp_atol for serial nt solves')
parser.add_argument('--ksp_rtol_t', type=float, default=1e-8, help='ksp_rtol for serial nt solves')
parser.add_argument('--paradiag_atol', type=float, default=1e-10, help='Absolute KSP tolerance for ParaDiag solvers.')
parser.add_argument('--paradiag_rtol', type=float, default=1e-8, help='Relative KSP tolerance for ParaDiag solvers.')
parser.add_argument('--theta', type=float, default=0.5, help='Off-centring parameter for both s propagation directions')
parser.add_argument('--direct_s', action='store_true')

args = parser.parse_known_args()
args = args[0]
timestepping = args.timestepping

# paradiag switch for debugging
paradiag_dt = args.paradiag_dt
paradiag_fs = args.paradiag_fs
paradiag_n = args.paradiag_n
paradiag_backward_n = args.paradiag_backward_n
paradiag_nf = args.paradiag_nf
paradiag_X = args.paradiag_X
paradiag_X_halo = args.paradiag_X_halo
paradiag_X_shift = args.paradiag_X_shift

serial_only = not any((
    paradiag_dt,
    paradiag_fs,
    paradiag_n,
    paradiag_backward_n,
    paradiag_nf,
    paradiag_X,
    paradiag_X_halo,
    paradiag_X_shift,
))

if paradiag_backward_n:
    assert paradiag_X, \
        "--paradiag_backward_n requires --paradiag_X"

assert sum([
    paradiag_X,
    paradiag_X_halo,
    paradiag_X_shift
]) <= 1, \
    "--paradiag_X, --paradiag_X_halo and --paradiag_X_shift are mutually exclusive"

print(args)

print('')
print('### === --- Setting up --- === ###')

# set arguments
ref_level = args.ref_level
hours = args.dt
dt = 60*60*hours
alpha = args.alpha #averaging window is [-alpha*dt, alpha*dt]
dts = alpha*dt/args.ns
dt_s = Constant(dts)
ns = args.ns
nt = args.nt
theta = Constant(args.theta)
name = args.filename
os.makedirs(name, exist_ok=True)

if nt % 2 == 1:
    print('nt is an odd number. exit')
    import sys; sys.exit()

# print out ppp
eigs = [0.003465, 0.007274, 0.014955] #maximum frequency for ref 3-5
eig = eigs[ref_level-3]
# if we are doing exp(tL) then minimum period is period of exp(it*eig)
# which is 2*pi/eig
min_period = 2*np.pi/eig
print("ds steps per min wavelength", min_period/dts)
print("dt steps per min wavelength", min_period/dt*nt)

if args.check:
    import sys; sys.exit()

# solver parameters
hparams = {
    #"snes_view": None,
    #"snes_lag_preconditioner": 10,
    #"snes_lag_preconditioner_persists": None,
    'mat_type': 'matfree',
    'ksp_type': 'gmres',
    #'ksp_monitor': None,
    #'ksp_converged_reason': None,
    'pc_type': 'python',
    'pc_python_type': 'firedrake.HybridizationPC',
    'hybridization': {'ksp_type': 'preonly',
                      'pc_type': 'lu',
                      'pc_factor_mat_solver_type': 'mumps'
                      }}
mparams = {
    #'ksp_monitor': None,
    'ksp_type': 'preonly',
    'pc_type': 'fieldsplit',
    'fieldsplit_0_ksp_type':'preonly',
    'fieldsplit_0_pc_type':'lu',
    'fieldsplit_0_pc_factor_mat_solver_type': 'mumps',
    'fieldsplit_1_ksp_type':'preonly',
    'fieldsplit_1_pc_type':'bjacobi',
    'fieldsplit_1_sub_pc_type':'ilu'
}

luparams = {
    'ksp_type': 'preonly',
    'pc_type': 'lu',
    'pc_factor_mat_solver_type': 'mumps'
}

monoparameters_ns = {
    #"snes_monitor": None,
    "snes_lag_preconditioner": -2,
    "snes_lag_preconditioner_persists": None,
    "mat_type": "matfree",
    "ksp_type": "gmres",
    #'ksp_monitor': None,
    #"ksp_monitor_true_residual": None,
    #"ksp_converged_reason": None,
    "ksp_atol": args.ksp_atol_s,
    "ksp_rtol": args.ksp_rtol_s,
    "ksp_max_it": 40,
    "pc_type": "python",
    "pc_python_type": "firedrake.PatchPC",
    "patch_pc_patch_save_operators": True,
    "patch_pc_patch_partition_of_unity": True,
    "patch_pc_patch_sub_mat_type": "seqdense",
    "patch_pc_patch_construct_dim": 0,
    "patch_pc_patch_construct_type": "star",
    "patch_pc_patch_local_type": "additive",
    "patch_pc_patch_precompute_element_tensors": True,
    "patch_pc_patch_symmetrise_sweep": False,
    "patch_sub_ksp_type": "preonly",
    "patch_sub_pc_type": "lu",
    #"patch_sub_pc_factor_shift_type": "nonzero",
}

monoparameters_nt = {
    #"snes_monitor": None,
    "snes_lag_preconditioner": nt,
    "snes_lag_preconditioner_persists": None,
    "mat_type": "matfree",
    "ksp_type": "gmres",
    #'ksp_monitor': None,
    #"ksp_monitor_true_residual": None,
    #"ksp_converged_reason": None,
    "ksp_atol": args.ksp_atol_t,
    "ksp_rtol": args.ksp_rtol_t,
    "ksp_max_it": 40,
    "pc_type": "python",
    "pc_python_type": "firedrake.PatchPC",
    "patch_pc_patch_save_operators": True,
    "patch_pc_patch_partition_of_unity": True,
    "patch_pc_patch_sub_mat_type": "seqdense",
    "patch_pc_patch_construct_dim": 0,
    "patch_pc_patch_construct_type": "star",
    "patch_pc_patch_local_type": "additive",
    "patch_pc_patch_precompute_element_tensors": True,
    "patch_pc_patch_symmetrise_sweep": False,
    "patch_sub_ksp_type": "preonly",
    "patch_sub_pc_type": "lu",
    #"patch_sub_pc_factor_shift_type": "nonzero",
}

# setup slice length
slice_length_t = int(nt/args.nslices)
assert(slice_length_t*args.nslices == nt)
slice_length_t_half = int(nt/2/args.nslices)
assert(slice_length_t_half*args.nslices == nt/2)
slice_length_s = int(ns/args.nslices)
assert(slice_length_s*args.nslices == ns)

# setup time_partition
time_partition_t = [slice_length_t for _ in range(args.nslices)]
time_partition_t_half = [slice_length_t_half for _ in range(args.nslices)]
time_partition_s = [slice_length_s for _ in range(args.nslices)]

# setup parameters for paradiag solve (the number of windows is fixed to 1)
block_parameters = luparams
solver_parameters_diag = {
    'snes_type': 'ksponly',
    'mat_type': 'matfree',
    'ksp_type': 'fgmres',
    #'snes_converged_reason': None,
    'ksp': {
        'monitor': None,
        'converged_reason': None,
        'atol': args.paradiag_atol,
        'rtol': args.paradiag_rtol,
        'stol': 1e-12,
    },
    'pc_type': 'python',
    'pc_python_type': 'asQ.CirculantPC',
    'circulant_alpha': args.alphap,
    'circulant_state': 'linear',
    'circulant_block': block_parameters,
    'aaos_jacobian_state': 'linear',
}

solver_parameters_diag_t = solver_parameters_diag
solver_parameters_diag_t_half = solver_parameters_diag
solver_parameters_diag_s = solver_parameters_diag

# setup ensemble
ensemble = asQ.create_ensemble(time_partition_t)
ensemble_rank = ensemble.ensemble_comm.rank

#some domain, parameters and FS setup
R0 = 6371220.
H0 = Constant(5960.)
mesh_degree = 3

if args.pickup:
    # pickup the mesh when --pickup is specified
    with CheckpointFile(os.path.join(name, name + ".h5"),
                        'r', comm=ensemble.comm) as checkpoint:
        mesh = checkpoint.load_mesh("mesh")
        X3 = checkpoint.load_function(mesh, "coordinates")
        timestepping_history = checkpoint.get_timestepping_history(mesh, name="Velocity")
        idx = int(timestepping_history["index"][-1])
        print("Picking up the result from ", name+".h5,", "last index is", idx)
        un = checkpoint.load_function(mesh, "Velocity", idx=idx)
        etan = checkpoint.load_function(mesh, "Elevation", idx=idx)
        t = timestepping_history["time"][-1]
        tdump = timestepping_history["tdump"][-1]
        tcheck = timestepping_history["tcheck"][-1]
        print("Restart from t = ", t, ", tdump = ", tdump, ", tcheck = ", tcheck)
    mesh.coordinates.assign(X3)
else:
    # create mesh
    mesh = IcosahedralSphereMesh(radius=R0, refinement_level=ref_level,
                                 degree=mesh_degree, name="mesh", comm=ensemble.comm)
    cx = SpatialCoordinate(mesh)
    mesh.init_cell_orientations(cx)
    print("Created mesh")
    # function for a curved mesh
    X3 = Function(mesh.coordinates.function_space(),name="coordinates").interpolate(mesh.coordinates)

# functions for a flat mesh
Vflat = VectorFunctionSpace(mesh, "CG", 1)
Xflat = Function(Vflat).interpolate(mesh.coordinates)
Xflat3 = Function(mesh.coordinates.function_space()).interpolate(Xflat)

cx, cy, cz = SpatialCoordinate(mesh)
outward_normals = interpolate(CellNormal(mesh),VectorFunctionSpace(mesh,"DG",mesh_degree))
DG2 = VectorFunctionSpace(mesh, "DG", 2)
outward_normals_appx = Function(DG2).interpolate(outward_normals)
perp = lambda u: cross(outward_normals_appx, u)
    
V1 = FunctionSpace(mesh, "BDM", 2)
V2 = FunctionSpace(mesh, "DG", 1)
W = MixedFunctionSpace((V1, V2))

One = Function(V2).assign(1.0)
Area = assemble(One*dx)

u, D = TrialFunctions(W)
v, phi = TestFunctions(W)

Omega = Constant(7.292e-5)  # rotation rate
f = 2*Omega*cz/Constant(R0)  # Coriolis parameter
g = Constant(9.8)  # Gravitational constant
b = Function(V2, name="Topography")
c = sqrt(g*H0)

if args.eta:
    H = H0 - b
else:
    H = H0

#Set up all at once functions
Wall = asQ.AllAtOnceFunction(ensemble, time_partition_t, W)
Wallh = asQ.AllAtOnceFunction(ensemble, time_partition_t_half, W)
Walls = asQ.AllAtOnceFunction(ensemble, time_partition_s, W)
Nall = asQ.AllAtOnceFunction(ensemble, time_partition_s, W)
Nall_new = asQ.AllAtOnceFunction(ensemble, time_partition_s, W)
Xall = asQ.AllAtOnceFunction(ensemble, time_partition_s, W)
RHS = asQ.AllAtOnceCofunction(ensemble, time_partition_s, W.dual())
RHS_new = asQ.AllAtOnceCofunction(ensemble, time_partition_s, W.dual())
RHS_halo = asQ.AllAtOnceCofunction(ensemble, time_partition_s, W.dual())

#all at once functions for reducing memory
Tall = asQ.AllAtOnceFunction(ensemble, time_partition_t, W)
Sall = asQ.AllAtOnceFunction(ensemble, time_partition_s, W)

#Set up the forward and backwards scatter discrete exponential operator
W0 = Function(W)
W1 = Function(W)
u0, D0 = split(W0)
u1, D1 = split(W1)

v, phi = TestFunctions(W)

if args.advection:
    ubar = Function(V1)

if args.dynamic_ubar:
    constant_jacobian = False
else:
    constant_jacobian = args.constant_jacobian

def advection(F, ubar, v, continuity=False, vector=False, upwind=True):
    """
    Advection of F by ubar using test function v
    """

    if continuity:
        L = -inner(grad(v), outer(ubar, F))*dx
    else:
        L = -inner(div(outer(v, ubar)), F)*dx
    n = FacetNormal(mesh)
    if upwind:
        un = 0.5*(dot(ubar, n) + abs(dot(ubar, n)))
    else:
        un = 0.5*(dot(ubar, n) - abs(dot(ubar, n)))
    L += dot(jump(v), (un('+')*F('+') - un('-')*F('-')))*dS
    if vector:
        L += un('+')*inner(v('-'), n('+')+n('-'))*inner(F('+'), n('+'))*dS
        L += un('-')*inner(v('+'), n('+')+n('-'))*inner(F('-'), n('-'))*dS
    return L

u, D = TrialFunctions(W)
uh = (1-theta)*u0 + theta*u
Dh = (1-theta)*D0 + theta*D

dt_ss = dt_s
# positive s outward propagation
F1p = (
    inner(v, u - u0) + dt_ss*inner(f*perp(uh),v) - dt_ss*g*Dh*div(v)
    + phi*(D - D0) + dt_ss*div(H*uh)*phi
)*dx

if args.advection:
    F1p += dt_ss*advection(uh, ubar, v, vector=True)
    F1p += dt_ss*advection(Dh, ubar, phi,
                           continuity=True, vector=False)
    
u0, D0 = split(W0)    

uh = (1-theta)*u1 + theta*u
Dh = (1-theta)*D1 + theta*D
# positive s inward propagation
F0p = (
    inner(v, u1 - u) + dt_ss*inner(f*perp(uh),v) - dt_ss*g*Dh*div(v)
    + phi*(D1 - D) + dt_ss*div(uh*H)*phi
)*dx

if args.advection:
    F0p += dt_ss*advection(uh, ubar, v, vector=True, upwind=False)
    F0p += dt_ss*advection(Dh, ubar, phi, vector=False,
                           continuity=True, upwind=False)

uh = (1-theta)*u0 + theta*u
Dh = (1-theta)*D0 + theta*D

dt_ss = -dt_s
# negative s outward  propagation
F1m = (
    inner(v, u - u0) + dt_ss*inner(f*perp(uh),v) - dt_ss*g*Dh*div(v)
    + phi*(D - D0) + dt_ss*div(uh*H)*phi
)*dx

if args.advection:
    F1m += dt_ss*advection(uh, ubar, v, vector=True, upwind=False)
    F1m += dt_ss*advection(Dh, ubar, phi, vector=False,
                           continuity=True, upwind=False)

uh = (1-theta)*u1 + theta*u
Dh = (1-theta)*D1 + theta*D
# negative s inward propagation
F0m = (
    inner(v, u1 - u) + dt_ss*inner(f*perp(uh),v) - dt_ss*g*Dh*div(v)
    + phi*(D1 - D) + dt_ss*div(uh*H)*phi
)*dx

if args.advection:
    F0m += dt_ss*advection(uh, ubar, v, vector=True)
    F0m += dt_ss*advection(Dh, ubar, phi, continuity=True, vector=False)


if args.advection:
    if args.direct_s:
        params = luparams
    else:
        params = monoparameters_ns
else:
    params = hparams

# Set up the forward scatter
forwardp_expProb = LinearVariationalProblem(lhs(F1p), rhs(F1p), W1,
                                            constant_jacobian=constant_jacobian)
forwardp_expsolver = LinearVariationalSolver(forwardp_expProb,
                                               solver_parameters=params)


forwardm_expProb = LinearVariationalProblem(lhs(F1m), rhs(F1m), W1,
                                            constant_jacobian=constant_jacobian)
forwardm_expsolver = LinearVariationalSolver(forwardm_expProb,
                                               solver_parameters=params)

# Set up the forward solver for dt propagation
if args.advection:
    params = monoparameters_nt
else:
    params = hparams

u, D = TrialFunctions(W)
uh = (u0+u)/2
Dh = (D0+D)/2

dt_ss = Constant(dt/nt)
# positive s outward propagation
F1p = (
    inner(v, u - u0) + dt_ss*inner(f*perp(uh),v) - dt_ss*g*Dh*div(v)
    + phi*(D - D0) + dt_ss*div(uh*H)*phi
)*dx

if args.advection:
    F1p += dt_ss*advection(uh, ubar, v, vector=True)
    F1p += dt_ss*advection(Dh, ubar, phi,
                           continuity=True, vector=False)

forwardp_expProb_dt = LinearVariationalProblem(lhs(F1p), rhs(F1p), W1,
                                            constant_jacobian=constant_jacobian)
forwardp_expsolver_dt = LinearVariationalSolver(forwardp_expProb_dt,
                                                solver_parameters=params)

### === --- Set up form_function and form_mass for ParaDiag --- === ###
def get_form_function(upwind=True):
    def form_function(u, D, v, phi, t):
        F1p = (inner(f*perp(u),v) - g*D*div(v) + div(u*H)*phi)*dx

        if args.advection:
            F1p += advection(u, ubar, v, vector=True, upwind=upwind)
            F1p += advection(D, ubar, phi,
                                 continuity=True, vector=False, upwind=upwind)
        return F1p
    return form_function

def form_mass(uu, up, vu, vp):
    return (inner(uu, vu) + up * vp) * dx


theta_dt = Constant(0.5)
if paradiag_dt:
    ### === --- Set up the forward solver for dt propagation --- === ###
    Tform = asQ.AllAtOnceForm(Tall, dt/nt, theta_dt, form_mass, get_form_function())
    propagate_form = Tform
    propagate_solver = asQ.AllAtOnceSolver(propagate_form, propagate_form.aaofunc,
                                           solver_parameters=solver_parameters_diag_t,
                                           options_prefix="propagate_solver")

    propagate_form_half = asQ.AllAtOnceForm(Wallh, dt/nt, theta_dt, form_mass, get_form_function())
    propagate_solver_half = asQ.AllAtOnceSolver(propagate_form_half, Wallh,
                                                solver_parameters=solver_parameters_diag_t_half,
                                                options_prefix="propagate_solver_half")

if paradiag_fs or paradiag_X or paradiag_X_halo or paradiag_X_shift:
    Sform_up = asQ.AllAtOnceForm(Sall, alpha*dt/ns, theta, form_mass, get_form_function(upwind=True))
    Wpform = Sform_up
    Wpsolver = asQ.AllAtOnceSolver(Wpform, Wpform.aaofunc,
                                   solver_parameters=solver_parameters_diag,
                                   options_prefix="Wpsolver")

    Sform_down = asQ.AllAtOnceForm(Sall, -alpha*dt/ns, theta, form_mass, get_form_function(upwind=False))
    Wmform = Sform_down
    Wmsolver = asQ.AllAtOnceSolver(Wmform, Wmform.aaofunc,
                                   solver_parameters=solver_parameters_diag,
                                   options_prefix="Wmsolver")

# Set up the backward scatter
if args.advection:
    if args.direct_s:
        params = luparams
    else:
        params = monoparameters_ns
else:
    params = hparams

backwardp_expProb = LinearVariationalProblem(lhs(F0p), rhs(F0p), W0,
                                             constant_jacobian=constant_jacobian)
backwardp_expsolver = LinearVariationalSolver(backwardp_expProb,
                                                solver_parameters=params)


backwardm_expProb = LinearVariationalProblem(lhs(F0m), rhs(F0m), W0,
                                             constant_jacobian=constant_jacobian)
backwardm_expsolver = LinearVariationalSolver(backwardm_expProb,
                                                solver_parameters=params)

# Set up the nonlinear operator W -> N(W)
gradperp = lambda f: perp(grad(f))
n = FacetNormal(mesh)
Upwind = 0.5 * (sign(dot(u1, n)) + 1)
both = lambda u: 2*avg(u)
K = 0.5*inner(u1, u1)
uup = 0.5 * (dot(u1, n) + abs(dot(u1, n)))

N = Function(W)
nu, nD = TrialFunctions(W)

vector_invariant = args.vector_invariant
# Sign confusions! We are solving for nu, nD, but
# equation is written in the form (nu, nD) - N(u1, D1) = 0.
L = inner(nu, v)*dx + nD*phi*dx
# Hack to unify code when no nonlinearity
Zero = Function(V2).assign(0.)
L += phi*Zero*dx
if not args.eta:
    L -= div(v)*g*b*dx

if not args.linear_velocity:
    if vector_invariant:
        L -= (
            + inner(perp(grad(inner(v, perp(u1)))), u1)*dx
            - inner(both(perp(n)*inner(v, perp(u1))),
                    both(Upwind*u1))*dS
            + div(v)*K*dx
        )
    else:
        L += advection(u1, u1, v, vector=True)
if not args.linear_height:
    if args.eta:
        L += advection(D1, u1, phi, continuity=True, vector=False)
    else:
        L += advection(D1-H, u1, phi, continuity=True, vector=False)

# for args.eta True we have eta_t + div(u(eta+H)) = eta_t + div(uH) + div(u*eta) [linear and nonlinear]
# otherwise we have D_t + div(uD) = D_t + div(uH) + div(u(D-H))
# noting that H = H0 - b when args.eta True and H = H0 otherwise

# combining with args.advection True
# for args.eta True we have eta_t + [div(uH) + div(ubar*eta)] + div(u*eta - ubar*eta) [linear in square brackets]
# otherwise we have D_t + [div(uH) + div(ubar*D)] + div((u(D-H) - ubar*D) [linear in square brackets]

if args.advection:
    if not args.linear_velocity:
        L -= advection(u1, ubar, v, vector=True)
    if not args.linear_height:
        if args.eta:
            L -= advection(D1, ubar, phi, continuity=True, vector=False)
        else:
            L -= advection(D1, ubar, phi, continuity=True, vector=False)

NProb = LinearVariationalProblem(lhs(L), rhs(L), N,
                                 constant_jacobian=constant_jacobian)
NSolver = LinearVariationalSolver(NProb,
                                  solver_parameters = mparams)


# Set up the backward gather
X0 = Function(W)
X1 = Function(W)
u0, D0 = split(X0)
u1, D1 = split(X1)

# exph(L ds) = (1 - ds/2*L)^{-1}(1 + ds/2*L)
# exph(-L ds) = (1 + ds/2*L)^{-1}(1 - ds/2*L)

# X^k = sum_{m=k}^M w_m (exph(-L ds))^(m-k) N(W_m)
# X^{M+1} = 0
# X^{k-1} = exph(-L ds)X^k + w_{k-1}*N(W_{k-1})
# (1 - ds/2*L)X^k + w_{k-1}*(1 + ds/2*L)N(W_{k-1}) = (1 + ds/2*L)X^{k-1}
# X^k - X^{k-1} - ds*L(X^{k-1/2} + ds/2*w_k N(W_{k-1})) + w_k N(W_{k-1}) = 0

# we propagate W back, compute N, use to propagate X back

w_k = Constant(1.0) # the weight
u, D = TrialFunctions(W)
nu, nD = split(N)

uh = theta*u + (1-theta)*u1 + theta*w_k*nu
Dh = theta*D + (1-theta)*D1 + theta*w_k*nD

dt_ss = dt_s
# positive s inward propagation
Fp = (
    inner(v, u1 - u) + dt_ss*inner(f*perp(uh),v) - dt_ss*g*Dh*div(v)
    + phi*(D1 - D) + dt_ss*div(uh*H)*phi
)*dx
Fp += (inner(v, w_k*nu) + phi*w_k*nD)*dx
if args.advection:
    # we are going backwards in time
    Fp += dt_ss*advection(uh, ubar, v, upwind=False, vector=True)
    Fp += dt_ss*advection(Dh, ubar, phi, continuity=True,
                          upwind=False, vector=False)

XProbp = LinearVariationalProblem(lhs(Fp), rhs(Fp), X0,
                                  constant_jacobian=constant_jacobian)
Xpsolver_serial = LinearVariationalSolver(XProbp,
                                  solver_parameters = params)

uh = theta*u + (1-theta)*u1 + theta*w_k*nu
Dh = theta*D + (1-theta)*D1 + theta*w_k*nD

dt_ss = -dt_s
# negative s inward propagation
Fm = (
    inner(v, u1 - u) + dt_ss*inner(f*perp(uh),v) - dt_ss*g*Dh*div(v)
    + phi*(D1 - D) + dt_ss*div(uh*H)*phi
)*dx
Fm += (inner(v, w_k*nu) + phi*w_k*nD)*dx
if args.advection:
    Fm += dt_ss*advection(uh, ubar, v, vector=True)
    Fm += dt_ss*advection(Dh, ubar, phi, continuity=True, vector=False)

XProbm = LinearVariationalProblem(lhs(Fm), rhs(Fm), X0,
                                  constant_jacobian=constant_jacobian)
Xmsolver_serial = LinearVariationalSolver(XProbm,
                                  solver_parameters = params)

if paradiag_X or paradiag_X_halo or paradiag_X_shift:
    uh = theta*w_k*nu
    Dh = theta*w_k*nD

    dt_ss = dt_s
    # positive s inward propagation
    Ftp = (
        inner(f*perp(uh),v) - g*Dh*div(v)
        + div(uh*H)*phi
    )*dx
    Ftp += (inner(v, w_k*nu)/dt_ss + phi*w_k*nD/dt_ss)*dx
    if args.advection:
        # we are going backwards in time
        Ftp += advection(uh, ubar, v, upwind=False, vector=True)
        Ftp += advection(Dh, ubar, phi, continuity=True,
                              upwind=False, vector=False)

    uh = theta*w_k*nu
    Dh = theta*w_k*nD

    dt_ss = -dt_s
    # negative s inward propagation
    Ftm = (
        inner(f*perp(uh),v) - g*Dh*div(v)
        + div(uh*H)*phi
    )*dx
    Ftm += (inner(v, w_k*nu)/dt_ss + phi*w_k*nD/dt_ss)*dx
    if args.advection:
        Ftm += advection(uh, ubar, v, vector=True, upwind=True)
        Ftm += advection(Dh, ubar, phi, continuity=True, vector=False, upwind=True)

if paradiag_nf:
    w_k = Constant(1.0) # the weight
    u, D = TrialFunctions(W)
    nu, nD = split(N)

    uh = theta*u + (1-theta)*u1 + theta*w_k*nu
    Dh = theta*D + (1-theta)*D1 + theta*w_k*nD

    dt_ss = dt_s
    # positive s inward propagation
    Fp = (
        inner(v, u1 - u) + dt_ss*inner(f*perp(uh),v) - dt_ss*g*Dh*div(v)
        + phi*(D1 - D) + dt_ss*div(uh*H)*phi
    )*dx
    Fp += (inner(v, w_k*nu) + phi*w_k*nD)*dx
    if args.advection:
        # we are going backwards in time
        Fp += dt_ss*advection(uh, ubar, v, upwind=False, vector=True)
        Fp += dt_ss*advection(Dh, ubar, phi, continuity=True,
                              upwind=False, vector=False)

    XProbp = LinearVariationalProblem(lhs(Fp), rhs(Fp), X0,
                                      constant_jacobian=constant_jacobian)
    Xpsolver_nf = LinearVariationalSolver(XProbp,
                                          solver_parameters=params)

    uh = theta*u + (1-theta)*u1 + theta*w_k*nu
    Dh = theta*D + (1-theta)*D1 + theta*w_k*nD

    dt_ss = -dt_s
    # negative s inward propagation
    Fm = (
        inner(v, u1 - u) + dt_ss*inner(f*perp(uh),v) - dt_ss*g*Dh*div(v)
        + phi*(D1 - D) + dt_ss*div(uh*H)*phi
    )*dx
    Fm += (inner(v, w_k*nu) + phi*w_k*nD)*dx
    if args.advection:
        Fm += dt_ss*advection(uh, ubar, v, upwind=True, vector=True)
        Fm += dt_ss*advection(Dh, ubar, phi, continuity=True,
                              upwind=True, vector=False)

    XProbm = LinearVariationalProblem(lhs(Fm), rhs(Fm), X0,
                                      constant_jacobian=constant_jacobian)
    Xmsolver_nf = LinearVariationalSolver(XProbm,
                                          solver_parameters=params)


# total number of points is 2ns + 1, because we have s=0
# after forward loop, W1 contains value at time ns*ds
# if we start with X^{ns+1}=0, then according to above
# (1 + ds/2*L)X^{ns} = w_k(1+ds/2*L)N(W_{ns})
# which is equivalent to X^{ns} = w_ns * N(W_ns)
# so everything is working
# we just need to change the order to
# compute N, use to propagate X back, propagate W back
# don't need to propagate W back on last step though

# true svals goes from -rho*dt/2 to rho*dt/2
# this is shifted to [0,1] and only compute the second half
svals = 0.5 + np.arange(ns+1)/(ns+1)/2
# don't include 1 because we'll get NaN
weights = np.exp(-1.0/svals/(1.0-svals))
# half the 0 point because it is counted twice
# once for positive s and once for negative s
weights[0] /= 2
# renormalise and then half because once for each sign
weights = weights/np.sum(weights)/2
# double the 0 point again
#weights[0] *= 2

print("weights = ", weights)
weights_r = []
for i in weights[::-1]:
    weights_r.append(float(i))
#print(weights_r)

offset_list = []
for i_rank in range(len(time_partition_s)):
    offset_list.append(sum(time_partition_s[:i_rank]))

def index2rank(index):
    for rank in range(len(offset_list)):
        if offset_list[rank] - index > 0:
            rank -= 1
            break
    return rank

def data_flip(Nall, Nall_new):

    mpi_requests = []

    for ilocal in range(time_partition_s[ensemble_rank]):
        iglobal = Nall.transform_index(ilocal, from_range='slice', to_range='window')
        target = ns-iglobal-1

        request_send = ensemble.isend(
            Nall[ilocal],
            dest=index2rank(target),
            tag=target)
        mpi_requests.extend(request_send)

        request_recv = ensemble.irecv(
            Nall_new[ilocal],
            source=index2rank(target),
            tag=iglobal)
        mpi_requests.extend(request_recv)

    MPI.Request.Waitall(mpi_requests)

Fall = asQ.AllAtOnceFunction(ensemble, time_partition_s, V2)
Fall_new = asQ.AllAtOnceFunction(ensemble, time_partition_s, V2)

for ilocal in range(time_partition_s[ensemble_rank]):
    iglobal = Fall.transform_index(ilocal, from_range='slice', to_range='window')
    Fall[ilocal].assign(iglobal)

data_flip(Fall, Fall_new)

for ilocal in range(time_partition_s[ensemble_rank]):
    iglobal = Fall_new.transform_index(ilocal, from_range='slice', to_range='window')
    i = ns-iglobal-1
    assert(norm(Fall_new[ilocal] - i) < 1.e-06)


### === --- Setup average() for averaging the nonlinearity in rk4 loop --- === ###
V = Function(W)
dVdt = Function(W)
Average = Function(W)
X_initial = Function(W)

if paradiag_backward_n:
    W_backward_serial = [Function(W) for _ in range(ns)]

def average(V, Average, t=None):
    if paradiag_X_shift or serial_only:
        get_dVdt(V, dVdt, positive=True, t=t)
        Average.assign(dt*dVdt)
        get_dVdt(V, dVdt, positive=False, t=t)
        Average.assign(Average + dt*dVdt)
    else:
        get_dVdt(V, dVdt, positive=True, t=t)
        W1.assign(dVdt)
        backwardp_expsolver.solve()
        Average.assign(dt*W0)
        get_dVdt(V, dVdt, positive=False, t=t)
        W1.assign(dVdt)
        backwardm_expsolver.solve()
        Average.assign(Average+dt*W0)
        W1.assign(V)
        NSolver.solve()
        Average.assign(Average+dt*2*Constant(weights[0])*N)


# Function to take in current state V and return dV/dt
def get_dVdt(V, dVdt, positive=True, t=None):
    # forward scatter
    if paradiag_fs:
        Walls.assign(V)
        with PETSc.Log.Event("forward propagation ds"):
            if positive:
                Wpsolver.aaofunc.assign(Walls)
                Wpsolver.solve()
                Walls.assign(Wpsolver.aaofunc)
            else:
                Wmsolver.aaofunc.assign(Walls)
                Wmsolver.solve()
                Walls.assign(Wmsolver.aaofunc)
        Walls.bcast_field(-1, W1)
    else:
        W0.assign(V)
        dt_s.assign(dts)
        for step in ProgressBar(f'average forward').iter(range(ns)):
            with PETSc.Log.Event("forward propagation ds"):
                if positive:
                    forwardp_expsolver.solve()
                else:
                    forwardm_expsolver.solve()
            W0.assign(W1)

    if paradiag_backward_n:
        # W1 already contains W_ns from
        # Walls.bcast_field(-1, W1)

        # store backward-reconstructed states
        for step in range(ns, 0, -1):
            W_backward_serial[step-1].assign(W1)
            if positive:
                backwardp_expsolver.solve()
            else:
                backwardm_expsolver.solve()

            W1.assign(W0)

        # now compute N from stored backward states
        for ilocal in range(time_partition_s[ensemble_rank]):

            iglobal = Nall.transform_index(
                ilocal,
                from_range='slice',
                to_range='window'
            )

            # iglobal = 0 corresponds to W_1
            W1.assign(W_backward_serial[iglobal])
            NSolver.solve()
            Nall[ilocal].assign(N)

    elif paradiag_n or paradiag_nf or paradiag_X:
        for step in range(time_partition_s[ensemble_rank]):
            # compute N and store them in Nall
            W1.assign(Walls[step])
            NSolver.solve()
            Nall[step].assign(N)

    # backwards gather
    # ================================================================
    # halo ParaDiag X path
    # ================================================================
    if paradiag_X_halo:

        # Build parallel backward W trajectory
        if positive:
            Wmsolver.aaofunc.zero()
            Wmsolver.aaofunc.initial_condition.assign(W1)
            Wmsolver.solve()
            Wback = Wmsolver.aaofunc
        else:
            Wpsolver.aaofunc.zero()
            Wpsolver.aaofunc.initial_condition.assign(W1)
            Wpsolver.solve()
            Wback = Wpsolver.aaofunc

        # Exchange only slice-boundary backward-W field
        Wback.update_time_halos()

        # Build RHS directly in backward ordering
        for ilocal in range(time_partition_s[ensemble_rank]):

            jglobal = Wback.transform_index(
                ilocal,
                from_range='slice',
                to_range='window'
            )

            physical_step = ns - jglobal

            if jglobal == 0:
                W1.assign(Wback.initial_condition)

            elif ilocal == 0:
                W1.assign(Wback.uprev)

            else:
                W1.assign(Wback[ilocal-1])

            NSolver.solve()

            w_k.assign(weights[physical_step])

            if positive:
                assemble(-Ftp, tensor=RHS_halo[ilocal])
            else:
                assemble(-Ftm, tensor=RHS_halo[ilocal])

        # Gather X with ParaDiag
        if positive:
            Wmsolver.aaofunc.zero()
            Wmsolver.solve(rhs=RHS_halo)
            Wmsolver.aaofunc.bcast_field(-1, dVdt)
        else:
            Wpsolver.aaofunc.zero()
            Wpsolver.solve(rhs=RHS_halo)
            Wpsolver.aaofunc.bcast_field(-1, dVdt)

    # ================================================================
    # shifted ParaDiag X path
    # ================================================================
    elif paradiag_X_shift:

        # ================================================================
        # Build parallel backward W trajectory
        #
        # initial_condition = W_ns
        # Wback[0]          = W_(ns-1)
        # ...
        # Wback[ns-2]       = W_1
        # Wback[ns-1]       = reconstructed W_0
        # ================================================================

        if positive:
            Wmsolver.aaofunc.zero()
            Wmsolver.aaofunc.initial_condition.assign(W1)
            Wmsolver.solve()
            Wback = Wmsolver.aaofunc

        else:
            Wpsolver.aaofunc.zero()
            Wpsolver.aaofunc.initial_condition.assign(W1)
            Wpsolver.solve()
            Wback = Wpsolver.aaofunc

        # ================================================================
        # Shift the X trajectory by one index.
        #
        # paradiag_X_halo path:
        #
        #     initial_condition = X_(ns+1) = 0
        #     aaofunc[0]        = X_ns
        #     ...
        #     aaofunc[-1]       = X_1
        #
        # paradiag_X_shift path (current path):
        #
        #     initial_condition = X_ns
        #     aaofunc[0]        = X_(ns-1)
        #     ...
        #     aaofunc[-1]       = X_0
        #
        # ================================================================

        # First construct X_ns = weights[ns] * N(W_ns)
        # This is redundant across all processors. 

        W1.assign(Wback.initial_condition)
        NSolver.solve()
        X_initial.assign(float(weights[ns]) * N)

        # Build shifted RHS for W_(ns-1), ..., W_1.
        # Centre weights are halved in advance.

        for ilocal in range(time_partition_s[ensemble_rank]):

            jglobal = Wback.transform_index(
                ilocal,
                from_range='slice',
                to_range='window'
            )
            physical_step = ns - 1 - jglobal

            W1.assign(Wback[ilocal])
            w_k.assign(weights[physical_step])
            NSolver.solve()

            if positive:
                assemble(-Ftp, tensor=RHS[ilocal])
            else:
                assemble(-Ftm, tensor=RHS[ilocal])

        # Gather X with ParaDiag, the last field is now X_0.
        # aaofunc[0] = X_(ns-1)
        # aaofunc[-1] = X_0

        if positive:
            Wmsolver.aaofunc.zero()
            Wmsolver.aaofunc.initial_condition.assign(X_initial)
            Wmsolver.solve(rhs=RHS)
            Wmsolver.aaofunc.bcast_field(-1, dVdt)
        else:
            Wpsolver.aaofunc.zero()
            Wpsolver.aaofunc.initial_condition.assign(X_initial)
            Wpsolver.solve(rhs=RHS)
            Wpsolver.aaofunc.bcast_field(-1, dVdt)

    # ================================================================
    # OLD paradiag_X path
    # ================================================================
    elif paradiag_X:

        for step in range(time_partition_s[ensemble_rank]):

            N.assign(Nall[step])

            step_W = Nall.transform_index(
                step,
                from_range='slice',
                to_range='window'
            )

            w_k.assign(weights[step_W + 1])

            if positive:
                assemble(-Ftp, tensor=RHS[step])
            else:
                assemble(-Ftm, tensor=RHS[step])

        data_flip(RHS, RHS_new)

        Xall.zero()

        if positive:
            Wmsolver.aaofunc.assign(Xall)
            Wmsolver.solve(rhs=RHS_new)
            Xall.assign(Wmsolver.aaofunc)
        else:
            Wpsolver.aaofunc.assign(Xall)
            Wpsolver.solve(rhs=RHS_new)
            Xall.assign(Wpsolver.aaofunc)

        Xall.bcast_field(-1, dVdt)

    elif paradiag_n:
        # solve backward process using Nall in serial
        X1.assign(0.)
        for step in ProgressBar(f'average backward').iter(range(ns, 0, -1)):
            # set N, w_k
            Nall.bcast_field(step-1, N)
            w_k.assign(weights[step])
            # propagate X back
            with PETSc.Log.Event("backward integration"):
                if positive:
                    Xpsolver_serial.solve()
                else:
                    Xmsolver_serial.solve()
            X1.assign(X0)
        # copy contents
        dVdt.assign(X0)

    elif paradiag_nf:
        # solve backward process using Nall and flipping to solve forward in serial
        X1.assign(0.)
        # flip the data in Nall
        data_flip(Nall, Nall_new)
        for step in ProgressBar(f'average forward after flipping').iter(range(ns)):
            # set N, w_k
            Nall_new.bcast_field(step, N)
            w_k.assign(weights_r[step])
            # propagate X back
            with PETSc.Log.Event("backward integration"):
                if positive:
                    Xpsolver_nf.solve()
                else:
                    Xmsolver_nf.solve()
            X1.assign(X0)
        # copy contents
        dVdt.assign(X0)

    else:
        # solve backward process in serial without paradiag
        X1.assign(0.)

        if serial_only:
            nend = -1
        else:
            nend = 0

        for step in ProgressBar(f'average backward').iter(range(ns, nend, -1)):

            # compute N
            with PETSc.Log.Event("nonlinearity"):
                NSolver.solve()

            # propagate X back
            with PETSc.Log.Event("backward integration"):
                w_k.assign(weights[step])

                if positive:
                    Xpsolver_serial.solve()
                else:
                    Xmsolver_serial.solve()

            X1.assign(X0)

            # back propagate W
            if step > 0:
                with PETSc.Log.Event("backward propagation ds"):
                    if positive:
                        backwardp_expsolver.solve()
                    else:
                        backwardm_expsolver.solve()

                W1.assign(W0)

        # copy contents
        dVdt.assign(X0)


# Function to apply forward propagation in t
def propagate(V_in, V_out, t=None, half=False):
    if paradiag_dt:
        if half:
            Wallh.assign(V_in)
            propagate_solver_half.solve()
            Wallh.bcast_field(-1, V_out)
        else:
            Wall.assign(V_in)
            propagate_solver.aaofunc.assign(Wall)
            propagate_solver.solve()
            Wall.assign(propagate_solver.aaofunc)
            Wall.bcast_field(-1, V_out)
    else:
        W0.assign(V_in)
        if half:
            nts = int(nt*0.5)
        else:
            nts = int(nt)
        # forward scatter
        for step in ProgressBar(f'propagate').iter(range(nts)):
            with PETSc.Log.Event("forward propagation dt"):
                forwardp_expsolver_dt.solve()
                W0.assign(W1)
        # copy contents
        V_out.assign(W1)

x = SpatialCoordinate(mesh)

# Topography
rl = pi/9.0
lambda_x = atan2(x[1]/R0, x[0]/R0)
lambda_c = -pi/2.0
phi_x = asin(x[2]/R0)
phi_c = pi/6.0
minarg = min_value(pow(rl, 2), pow(phi_x - phi_c, 2) + pow(lambda_x - lambda_c, 2))
bexpr = 2000.0*(1 - sqrt(minarg)/rl)
b.interpolate(bexpr)

# set u_expr, eta_expr
u_0 = 20.0  # maximum amplitude of the zonal wind [m/s]
u_max = Constant(u_0)
u_expr = as_vector([-u_max*x[1]/R0, u_max*x[0]/R0, 0.0])
eta_expr = - ((R0 * Omega * u_max + u_max*u_max/2.0)*(x[2]*x[2]/(R0*R0)))/g

# set un, etan, Dn
if args.pickup:
    if args.eta:
        Dn = Function(V2, name="Depth").interpolate(etan)
    else:
        Dn = Function(V2, name="Depth").interpolate(etan + H0 - b)
else:
    un = Function(V1, name="Velocity").project(u_expr)
    etan = Function(V2, name="Elevation").interpolate(eta_expr)
    if args.eta:
        Dn = Function(V2, name="Depth").interpolate(eta_expr)
    else:
        Dn = Function(V2, name="Depth").interpolate(eta_expr + H0 - b)

# set uini, etaini for debug
uini = Function(V1, name="Velocity0").project(u_expr)
etaini = Function(V2, name="Elevation0").interpolate(eta_expr)
if args.eta:
    Dnini = Function(V2, name="Depth0").interpolate(eta_expr)
else:
    Dnini = Function(V2, name="Depth0").interpolate(eta_expr + H0 - b)

# set up parameters for time loop
tmax = 60.*60.*args.tmax
dumpt = args.dumpt*60.*60.
checkt = args.checkt*60.*60.
if not args.pickup:
    t = 0.
    tdump = 0.
    tcheck = 0.
    idx = 0
is_last_slice = Wall.layout.is_local(-1)

# set ubar
if args.advection:
    # projection solve removes divergent parts
    u, p = TrialFunctions(W)
    w, q = TestFunctions(W)

    if args.dynamic_ubar:
        u_reference = un
    else:
        u_reference = uini

    eqn = (
        inner(w, u) - div(w)*p
        + q*div(u+u_reference)
        )*dx
    Uproj = Function(W)

    projection_problem = LinearVariationalProblem(lhs(eqn), rhs(eqn), Uproj)
    v_basis = VectorSpaceBasis(constant=True, comm=COMM_WORLD)
    nullspace = MixedVectorSpaceBasis(W, [W.sub(0), v_basis])
    projection_solver = LinearVariationalSolver(projection_problem, nullspace=nullspace,
                                                solver_parameters = hparams)
    projection_solver.solve()
    u, _ = Uproj.subfunctions
    ubar.assign(u_reference + u)

# set up PV solver for visualisation
Vf = FunctionSpace(mesh, "CG", 3)
PV = Function(Vf, name="PotentialVorticity")
gamma = TestFunction(Vf)
q = TrialFunction(Vf)
Coriolis = Function(Vf).interpolate(f)
a = q*gamma*(etan+H0-b)*dx
L = (- inner(perp(grad(gamma)), un))*dx + gamma*Coriolis*dx
PVproblem = LinearVariationalProblem(a, L, PV)
PVsolver = LinearVariationalSolver(PVproblem, solver_parameters={"ksp_type": "cg"})

##############################################################################
# Time loop
##############################################################################
print('')
print('### === --- Calculating parallel solution --- === ###')

if is_last_slice:
    file_sw = output.VTKFile(os.path.join(name, name + '.pvd'),
                             mode="a", comm=ensemble.comm)

if not args.pickup:
    if is_last_slice:
        # dump initial condition when --pickup is not specified
        PVsolver.solve()
        file_sw.write(un, etan, PV, b)

        # create checkpoint file and save initial condition
        mesh.coordinates.assign(Xflat3)
        with CheckpointFile(os.path.join(name, name + ".h5"),
                            'w', comm=ensemble.comm) as checkpoint:
            checkpoint.save_mesh(mesh)
            checkpoint.save_function(b)
            checkpoint.save_function(X3)
            checkpoint.save_function(un, idx=idx, timestepping_info={
                "time": t, "tdump": tdump, "tcheck": tcheck})
            checkpoint.save_function(etan, idx=idx, timestepping_info={
                "time": t, "tdump": tdump, "tcheck": tcheck})
            checkpoint.save_function(PV, idx=idx, timestepping_info={
                "time": t, "tdump": tdump, "tcheck": tcheck})
            print("Checkpointed at t = ", t, "idx = ", idx, comm=ensemble.comm)
        mesh.coordinates.assign(X3)

# calculate integrals and norms for debug
etaintegral = assemble(etan * etan * dx)
print('elevation integral', etaintegral)
uintegral = assemble(dot(un,un)*dx)
print('velocity integral', uintegral)
etanorm = errornorm(etan, etaini)/norm(etaini)
unorm = errornorm(un, uini, norm_type="Hdiv")/norm(uini, norm_type="Hdiv")
print('etanorm', etanorm, 'unorm', unorm)

# initial mass to calculate mass error for debug
mass0 = assemble(Dnini*dx)
print('initial mass', mass0)

# setup variables to store intermidiate data
U0 = Function(W)
U1 = Function(W)
U2 = Function(W)
U3 = Function(W)
Ustar = Function(W)
V1 = Function(W)
V2 = Function(W)
V3 = Function(W)

# set up initial conditions
U_u, U_D = U0.subfunctions
U1_u, U1_D = U1.subfunctions
U_u.assign(un)
U_D.assign(Dn)

### === --- start time loop --- === ###
print("Sarting the time loop. tmax = ", tmax)
while t < tmax - 0.5*dt:
    print("At the start of time step at t = ", t, ", dt = ", dt, ", tmax = ", tmax)
    t += dt
    tdump += dt
    tcheck += dt

    if timestepping == 'heuns':
        # V_t = <exp(-(t+s)L)N(exp((t+s)L)V)>_s

        # V^* = V^n + dt*f(V^n)
        # V^{n+1} = V^n + dt*f((V^n + V^*)/2)

        # V = exp(-tL)U
        # U = exp(tL)V

        # STEP 1
        # t is time at start of timestep
        # exp(-(t+dt)L)U^* = exp(-tL)U^n + dt*<exp(-(t+s)L)N(
        #                                         exp((t+s)L)V^n)>_s
        # exp(-(t+dt)L)U^* = exp(-tL)U^n + dt*<exp(-(t+s)L)N(exp(sL)U^n)>_s
        # so
        # U^* = exp(dt L)[ U^n + dt*<exp(-sL)N(exp(sL)U^n)>_s]

        # STEP 2
        # exp(-(t+dt)L)U^{n+1} = exp(-tL)U^n + dt*<
        #                  exp(-(t+s)L)N(exp((t+s)L)V^n)/2
        #                +exp(-(t+dt+s)L)N(exp((t+dt+s)L)V^*)/2>
        # so
        # exp(-(t+dt)L)U^{n+1} = exp(-tL)U^n + dt*<
        #                  exp(-(t+s)L)N(exp(sL)U^n)/2
        #                +exp(-(t+dt+s)L)N(exp(sL)U^*)/2>
        # s0
        # U^{n+1} = exp(dt L)[U^n + dt*<
        #                  exp(-sL)N(exp(sL)U^n)>/2]
        #                +dt*<exp(-sL)N(exp(sL)U^*)>/2
        #         = exp(dt L)U^n/2 + U^*/2 + dt*<exp(-sL)N(exp(sL)U^*)>/2

        # steps are then
        # Compute B^n = exp(dt L)U^n
        print("RK stage 1")
        propagate(U0, U1, t=t)
        if not args.linear:
            U1 /= 2

            # Compute U^* = exp(dt L)[ U^n + dt*<exp(-sL)N(exp(sL)U^n)>_s]
            get_dVdt(U0, dVdt, positive=True, t=t)
            Ustar.assign(U0 + dt*dVdt)
            get_dVdt(U0, dVdt, positive=False, t=t)
            Ustar += dt*dVdt
            propagate(Ustar, Ustar, t=t)
            # compute U^{n+1} = (B^n + U^*)/2 + dt*<exp(-sL)N(exp(sL)U^*)>/2
            print("RK stage 2")
            get_dVdt(Ustar, dVdt, positive=True, t=t)
            U1 += Ustar/2 + dt*dVdt/2
            get_dVdt(Ustar, dVdt, positive=False, t=t)
            U1 += dt*dVdt/2
        # start all over again
        U0.assign(U1)
    elif timestepping == 'rk4':
        print("RK stage 1")
        average(U0, V1, t=t)
        U1.assign(U0 + V1/2)

        print("RK stage 2")
        propagate(U1, U1, t=t, half=True)
        average(U1, V2, t=t)
        propagate(U0, V, t=t, half=True)
        U2.assign(V + V2/2)

        print("RK stage 3")
        average(U2, V3, t=t)
        U3.assign(V + V3)

        print("RK stage 4")
        U1.assign(V2 + V3)
        propagate(U1, U2, t=t, half=True)
        propagate(U3, V3, t=t, half=True)
        average(V3, U3, t=t)
        propagate(V1, U1, t=t)
        propagate(U0, V, t=t)
        U0.assign(V + 1/6*U1 + 1/3*U2 + 1/6*U3)

    print("mass error", (mass0-assemble(U_D*dx))/Area)

    un.assign(U_u)
    Dn.assign(U_D)
    if args.eta:
        etan.assign(Dn)
    else:
        etan.assign(Dn-H0+b)

    #calculate integrals and norms for debug (every time step)
    etaintegral = assemble(etan * etan * dx)
    print('elevation integral', etaintegral)
    uintegral = assemble(dot(un,un)*dx)
    print('velocity integral', uintegral)
    etanorm = errornorm(etan, etaini)/norm(etaini)
    unorm = errornorm(un, uini, norm_type="Hdiv")/norm(uini, norm_type="Hdiv")
    print('etanorm', etanorm, 'unorm', unorm)

    #update ubar (every time step)
    if args.dynamic_ubar:
        projection_solver.solve()
        u, _ = Uproj.subfunctions
        ubar.assign(un + u)

    #dump results every tdump hours
    if tdump > dumpt - dt*0.5:
        if is_last_slice:
            PVsolver.solve()
            file_sw.write(un, etan, PV, b)
        tdump -= dumpt
        print("dumped results at t =", t)

    #checkpointing every tcheck hours
    if tcheck > checkt - dt*0.5:
        tcheck -= checkt
        idx += 1
        if is_last_slice:
            PVsolver.solve()
            mesh.coordinates.assign(Xflat3)
            with CheckpointFile(os.path.join(name, name + ".h5"),
                                'a', comm=ensemble.comm) as checkpoint:
                checkpoint.save_function(un, idx=idx, timestepping_info={
                    "time": t, "tdump": tdump, "tcheck": tcheck})
                checkpoint.save_function(etan, idx=idx, timestepping_info={
                    "time": t, "tdump": tdump, "tcheck": tcheck})
                checkpoint.save_function(PV, idx=idx, timestepping_info={
                    "time": t, "tdump": tdump, "tcheck": tcheck})
            mesh.coordinates.assign(X3)
        print("Checkpointed at t = ", t, "idx = ", idx)

print("Completed calculation at t = ", t/3600, "hours")

#print out vintegral, etanorm, unorm at the end of the calculation
etaintegral = assemble(etan * etan * dx)
print('elevation integral at the end of the calculation', etaintegral)
uintegral = assemble(dot(un,un)*dx)
print('velocity integral at the end of the calculation', uintegral)
etanorm = errornorm(etan, etaini)/norm(etaini)
unorm = errornorm(un, uini, norm_type="Hdiv")/norm(uini, norm_type="Hdiv")
print('etanorm at the end of the calculation', etanorm)
print('unorm at the end of the calculation', unorm)

# Original integrals
velocity_original = assemble(dot(un, un) * dx)
elevation_original = assemble(etan * etan * dx)

### === --- Test checkpoint file for debug --- === ###
print('')
print('### === --- Test Checkpointing --- === ###')

ensemble.global_comm.Barrier()

#open checkpoint and pickup results at the last index
with CheckpointFile(os.path.join(name, name + ".h5"),
                    'r', comm=ensemble.comm) as checkpoint:
    mesh_loaded = checkpoint.load_mesh("mesh")
    uini_loaded = checkpoint.load_function(mesh_loaded, "Velocity", idx=0)
    etaini_loaded = checkpoint.load_function(mesh_loaded, "Elevation", idx=0)
    X3_loaded = checkpoint.load_function(mesh_loaded, "coordinates")
    history = checkpoint.get_timestepping_history(mesh_loaded, name="Velocity")
    last_index = int(history["index"][-1])
    last_time = history["time"][last_index]
    print("Pick up results at t = ", last_time)
    un_loaded = checkpoint.load_function(mesh_loaded, "Velocity", idx=last_index)
    etan_loaded = checkpoint.load_function(mesh_loaded, "Elevation", idx=last_index)

#print out timestepping history
print("timestepping_history = ", history)

#calculate velocity integral, etanorm and unorm at the last index
mesh_loaded.coordinates.assign(X3_loaded)
etaintegral = assemble(etan_loaded * etan_loaded * dx)
print("elevation integral", etaintegral)
uintegral = assemble(dot(un_loaded,un_loaded)*dx)
print("velocity integral", uintegral)
etanorm = errornorm(etan_loaded, etaini_loaded)/norm(etaini_loaded)
unorm = errornorm(un_loaded, uini_loaded, norm_type="Hdiv")/norm(uini_loaded, norm_type="Hdiv")
print('etanorm', etanorm, 'unorm', unorm)

# Loaded integrals
velocity_loaded = assemble(dot(un_loaded, un_loaded) * dx)
elevation_loaded = assemble(etan_loaded * etan_loaded * dx)

# Compare
def compare(label, original, loaded):
    absolute_difference = abs(original - loaded)
    relative_difference = absolute_difference / abs(original)

    print(f"\n{label}")
    print("Original integral =", original)
    print("Reloaded integral =", loaded)
    print("Absolute difference =", absolute_difference)
    print("Relative difference =", relative_difference)

if np.isclose(t, last_time, rtol=0, atol=1e-8):
    compare("BDM2 Velocity", velocity_original, velocity_loaded)
    compare("DG1 Elevation", elevation_original, elevation_loaded)
else:
    print("Skipping comparison: final time differs from checkpoint time.")
