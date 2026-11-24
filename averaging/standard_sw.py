from firedrake import *
from math import pi
from math import ceil
from firedrake.petsc import PETSc
import numpy as np
import argparse
import os
print = PETSc.Sys.Print

#get command arguments
parser = argparse.ArgumentParser(description='Williamson 5 testcase for averaged propagator.')
parser.add_argument('--ref_level', type=int, default=3, help='Refinement level of icosahedral grid. Default 4.')
parser.add_argument('--tmax', type=float, default=360, help='Final time in hours. Default 24x15=360.')
parser.add_argument('--dumpt', type=float, default=24, help='Dump time in hours. Default 24.')
parser.add_argument('--checkt', type=float, default=6, help='Create checkpointing file every checkt hours. Default 6.')
parser.add_argument('--dt', type=float, default=1800, help='Timestep for the standard model in seconds. Default 45.')
parser.add_argument('--filename', type=str, default='standard')
parser.add_argument('--pickup', action='store_true', help='Pickup the result from the checkpoint.')

args = parser.parse_known_args()
args = args[0]
ref_level = args.ref_level
name = args.filename
os.makedirs(name, exist_ok=True)
dt = args.dt
print(args)

#parameters
R0 = 6371220.
R = Constant(R0)
H = Constant(5960.)
Omega = Constant(7.292e-5)  # rotation rate
g = Constant(9.8)  # Gravitational constant
mesh_degree = 3

if args.pickup:
    # pickup the mesh and fields when --pickup is specified
    with CheckpointFile(os.path.join(name, name + ".h5"),
                        'r') as checkpoint:
        mesh = checkpoint.load_mesh("mesh")
        X3 = checkpoint.load_function(mesh, "coordinates")
        timestepping_history = checkpoint.get_timestepping_history(
            mesh, name="Velocity")
        idx = int(timestepping_history["index"][-1])
        print("Picking up the result from ", name+".h5,",
              "last index is", idx)
        un = checkpoint.load_function(mesh, "Velocity", idx=idx)
        etan = checkpoint.load_function(mesh, "Elevation", idx=idx)
        t = timestepping_history["time"][-1]
        tdump = timestepping_history["tdump"][-1]
        tcheck = timestepping_history["tcheck"][-1]
        print("Restart from t = ", t,
              ", tdump = ", tdump, ", tcheck = ", tcheck)
    mesh.coordinates.assign(X3)
else:
    # create mesh
    mesh = IcosahedralSphereMesh(radius=R0,
                                 refinement_level=ref_level,
                                 degree=mesh_degree, name="mesh")
    x = SpatialCoordinate(mesh)
    mesh.init_cell_orientations(x)
    print("Created mesh")

    # function for a curved mesh
    X3 = Function(mesh.coordinates.function_space(),
                  name="coordinates").interpolate(mesh.coordinates)

# functions for a flat mesh
Vflat = VectorFunctionSpace(mesh, "CG", 1)
Xflat = Function(Vflat).interpolate(mesh.coordinates)
Xflat3 = Function(mesh.coordinates.function_space()).interpolate(Xflat)

x = SpatialCoordinate(mesh)
outward_normals = interpolate(CellNormal(mesh),VectorFunctionSpace(mesh,"DG",mesh_degree))
perp = lambda u: cross(outward_normals, u)
V1 = FunctionSpace(mesh, "BDM", 2)
V2 = FunctionSpace(mesh, "DG", 1)
W = MixedFunctionSpace((V1, V2))
f_expr = 2 * Omega * x[2] / R
Vf = FunctionSpace(mesh, "CG", 3)
f = Function(Vf).interpolate(f_expr)    # Coriolis frequency
u_0 = 20.0  # maximum amplitude of the zonal wind [m/s]
u_max = Constant(u_0)
u_expr = as_vector([-u_max*x[1]/R, u_max*x[0]/R, 0.0])
eta_expr = -((R*Omega*u_max+u_max*u_max/2.0)*(x[2]*x[2]/(R*R)))/g
h_expr = eta_expr + H

#topography (D = H + eta - b)
rl = pi/9.0
lambda_x = atan2(x[1]/R0, x[0]/R0)
lambda_c = -pi/2.0
phi_x = asin(x[2]/R0)
phi_c = pi/6.0
minarg = min_value(pow(rl, 2), pow(phi_x - phi_c, 2) + pow(lambda_x - lambda_c, 2))
bexpr = 2000.0*(1 - sqrt(minarg)/rl)
b = Function(V2, name="Topography")
b.interpolate(bexpr)

# parameters for timestepping
tmax = 60.*60.*args.tmax
dumpt = args.dumpt*60.*60.
checkt = args.checkt*60.*60.
k_max = 4
if not args.pickup:
    t = 0.
    tdump = 0.
    tcheck = 0.
    idx = 0

# set un, etan, hn
if args.pickup:
    hn = Function(V2, name="Depth").interpolate(etan + H - b)
else:
    un = Function(V1, name="Velocity").project(u_expr)
    etan = Function(V2, name="Elevation").interpolate(eta_expr)
    hn = Function(V2, name="Depth").interpolate(h_expr)
    hn -= b

#set uini, etaini for debug
uini = Function(V1, name="Velocity0").project(u_expr)
etaini = Function(V2, name="Elevation0").interpolate(eta_expr)

#setup PV solver
PV = Function(Vf, name="PotentialVorticity")
gamma = TestFunction(Vf)
q = TrialFunction(Vf)
D = hn
a = q*gamma*D*dx
L = (- inner(perp(grad(gamma)), un))*dx + gamma*f*dx
PVproblem = LinearVariationalProblem(a, L, PV)
PVsolver = LinearVariationalSolver(PVproblem, solver_parameters={"ksp_type": "cg"})
PVsolver.solve()

file_sw = output.VTKFile(os.path.join(name, name + '.pvd'), mode="a")
if not args.pickup:
    # dump initial condition
    file_sw.write(un, etan, PV, b)
    # create checkpoint file and save initial condition
    mesh.coordinates.assign(Xflat3)
    with CheckpointFile(os.path.join(name, name + ".h5"), 'w') as checkpoint:
        checkpoint.save_mesh(mesh)
        checkpoint.save_function(b)
        checkpoint.save_function(X3)
        checkpoint.save_function(un, idx=idx,
                                 timestepping_info={"time": t, "tdump": tdump, "tcheck": tcheck})
        checkpoint.save_function(etan, idx=idx,
                                 timestepping_info={"time": t, "tdump": tdump, "tcheck": tcheck})
        checkpoint.save_function(PV, idx=idx,
                                 timestepping_info={"time": t, "tdump": tdump, "tcheck": tcheck})
        print("Checkpointed at t = ", t, "idx = ", idx)
    mesh.coordinates.assign(X3)

# calculate integrals and norms for debug
etaintegral = assemble(etan * etan * dx)
print('elevation integral', etaintegral)
uintegral = assemble(dot(un, un)*dx)
print('velocity integral', uintegral)
etanorm = errornorm(etan, etaini)/norm(etaini)
unorm = errornorm(un, uini, norm_type="Hdiv")/norm(uini, norm_type="Hdiv")
print('etanorm', etanorm, 'unorm', unorm)

##############################################################################
# Set up solvers
##############################################################################
# Set up depth advection solver (DG upwinded scheme)
up = Function(V1)
hp = Function(V2)
hpt = Function(V2)
h = TrialFunction(V2)
phi = TestFunction(V2)
hh = 0.5 * (hn + h)
uh = 0.5 * (un + up)
n = FacetNormal(mesh)
uup = 0.5 * (dot(uh, n) + abs(dot(uh, n)))
Heqn = ((h - hn)*phi*dx - dt*inner(grad(phi), uh*hh)*dx
        + dt*jump(phi)*(uup('+')*hh('+')-uup('-')*hh('-'))*dS)
Hproblem = LinearVariationalProblem(lhs(Heqn), rhs(Heqn), hpt)
lu_params = {'ksp_type': 'preonly',
             'pc_type': 'lu',
             'pc_factor_mat_solver_type': 'mumps'}
Hsolver = LinearVariationalSolver(Hproblem,
                                  solver_parameters=lu_params,
                                  options_prefix="H-advection")

# Velocity advection (Natale et. al (2016) extended to SWE)
upt = Function(V1)
u = TrialFunction(V1)
v = TestFunction(V1)
hh = 0.5 * (hn + hp)
ubar = 0.5 * (un + up)
uup = 0.5 * (dot(ubar, n) + abs(dot(ubar, n)))
uh = 0.5 * (un + u)
Upwind = 0.5 * (sign(dot(ubar, n)) + 1)
K = 0.5 * (inner(0.5 * (un + up), 0.5 * (un + up)))
both = lambda u: 2*avg(u)
#outward_normals = CellNormal(mesh)
perp = lambda arg: cross(outward_normals, arg)
Ueqn = (inner(u - un, v)*dx + dt*inner(perp(uh)*f, v)*dx
        - dt*inner(perp(grad(inner(v, perp(ubar)))), uh)*dx
        + dt*inner(both(perp(n)*inner(v, perp(ubar))),
                   both(Upwind*uh))*dS
        - dt*div(v)*(g*(hh + b) + K)*dx)
Uproblem = LinearVariationalProblem(lhs(Ueqn), rhs(Ueqn), upt)
Usolver = LinearVariationalSolver(Uproblem,
                                  solver_parameters=lu_params,
                                  options_prefix="U-advection")

# Linear solver for incremental updates
HU = Function(W)
deltaU, deltaH = HU.subfunctions
w, phi = TestFunctions(W)
du, dh = TrialFunctions(W)
alpha = 0.5
HUlhs = (inner(w, du + alpha*dt*f*perp(du))*dx
         - alpha*dt*div(w)*g*dh*dx
         + phi*(dh + alpha*dt*H*div(du))*dx)
HUrhs = -inner(w, up - upt)*dx - phi*(hp - hpt)*dx
HUproblem = LinearVariationalProblem(HUlhs, HUrhs, HU)
params = {'ksp_type': 'preonly',
          'mat_type': 'aij',
          'pc_type': 'lu',
          'pc_factor_mat_solver_type': 'mumps'}
HUsolver = LinearVariationalSolver(HUproblem,
                                   solver_parameters=params,
                                   options_prefix="impl-solve")

##############################################################################
# Time loop
##############################################################################
#start time loop
print('tmax', tmax, 'dt', dt)
while t < tmax - 0.5*dt:
    print("at the start of time step at t = ", t, ", dt = ", dt, ", tmax = ", tmax)
    t += dt
    tdump += dt
    tcheck += dt

    up.assign(un)
    hp.assign(hn)

    #start picard cycle
    for i in range(k_max):
        #advect to get candidates
        Hsolver.solve()
        Usolver.solve()

        #linear solve for updates
        HUsolver.solve()

        #increment updates
        up += deltaU
        hp += deltaH

    #update fields for next time step
    un.assign(up)
    hn.assign(hp)
    etan.assign(hn + b - H)

    # calculate integrals and norms for debug
    etaintegral = assemble(etan * etan * dx)
    print('elevation integral', etaintegral)
    uintegral = assemble(dot(un, un)*dx)
    print('velocity integral', uintegral)
    etanorm = errornorm(etan, etaini)/norm(etaini)
    unorm = errornorm(un, uini, norm_type="Hdiv")/norm(uini, norm_type="Hdiv")
    print('etanorm', etanorm, 'unorm', unorm)

    #dumping results
    if tdump > dumpt - dt*0.5:
        #dump results
        PVsolver.solve()
        file_sw.write(un, etan, PV, b)
        tdump -= dumpt
        print("dumped results at t =", t)

    # create checkpointing file every checkt hours
    if tcheck > checkt - dt*0.5:
        tcheck -= checkt
        idx += 1
        PVsolver.solve()
        mesh.coordinates.assign(Xflat3)
        with CheckpointFile(os.path.join(name, name + ".h5"), 'a') as checkpoint:
            checkpoint.save_function(un, idx=idx,
                                     timestepping_info={"time": t, "tdump": tdump, "tcheck": tcheck})
            checkpoint.save_function(etan, idx=idx,
                                     timestepping_info={"time": t, "tdump": tdump, "tcheck": tcheck})
            checkpoint.save_function(PV, idx=idx,
                                     timestepping_info={"time": t, "tdump": tdump,"tcheck": tcheck})
        mesh.coordinates.assign(X3)
        print("Checkpointed at t = ", t, "idx = ", idx)

print("Completed calculation at t = ", t/3600, "hours")

# print out integrals and norms at the end of the calculation
etaintegral = assemble(etan * etan * dx)
print('elevation integral at the end of the calculation', etaintegral)
uintegral = assemble(dot(un, un)*dx)
print('velocity integral at the end of the calculation', uintegral)
etanorm = errornorm(etan, etaini)/norm(etaini)
unorm = errornorm(un, uini, norm_type="Hdiv")/norm(uini, norm_type="Hdiv")
print('etanorm at the end of the calculation', etanorm)
print('unorm at the end of the calculation', unorm)

# Original integrals
velocity_original = uintegral
elevation_original = etaintegral

### === --- Test checkpoint file for debug --- === ###
print('')
print('### === --- Test Checkpointing --- === ###')

# open checkpoint and pickup results at the last index
with CheckpointFile(os.path.join(name, name + ".h5"),
                    'r') as checkpoint:
    mesh_loaded = checkpoint.load_mesh("mesh")
    uini_loaded = checkpoint.load_function(mesh_loaded, "Velocity", idx=0)
    etaini_loaded = checkpoint.load_function(mesh_loaded, "Elevation", idx=0)
    X3_loaded = checkpoint.load_function(mesh_loaded, "coordinates")

    history = checkpoint.get_timestepping_history(
        mesh_loaded, name="Velocity")
    last_index = int(history["index"][-1])
    last_time = history["time"][-1]

    print("Pick up results at t = ", last_time)

    un_loaded = checkpoint.load_function(
        mesh_loaded, "Velocity", idx=last_index)
    etan_loaded = checkpoint.load_function(
        mesh_loaded, "Elevation", idx=last_index)

# print out timestepping history
print("timestepping_history = ", history)

# restore curved mesh
mesh_loaded.coordinates.assign(X3_loaded)

# calculate integrals and norms at the last index
etaintegral = assemble(etan_loaded * etan_loaded * dx)
print("elevation integral", etaintegral)
uintegral = assemble(dot(un_loaded, un_loaded)*dx)
print("velocity integral", uintegral)

etanorm = errornorm(etan_loaded, etaini_loaded)/norm(etaini_loaded)
unorm = errornorm(un_loaded, uini_loaded, norm_type="Hdiv")/norm(uini_loaded, norm_type="Hdiv")
print('etanorm', etanorm, 'unorm', unorm)

# Loaded integrals
velocity_loaded = uintegral
elevation_loaded = etaintegral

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
