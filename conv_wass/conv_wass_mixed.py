from firedrake import *

n = 200
mesh = UnitSquareMesh(n, n)
x, y = SpatialCoordinate(mesh)

eps0 = Constant(1)

DG0 = FunctionSpace(mesh, "DG", 0)
mu0 = Function(DG0)
mu1 = Function(DG0)

tol = 1.e-10
xc1 = conditional(x> 0.2-tol, conditional(x < 0.6+tol, 1, 0), 0)
yc1 = conditional(y> 0.2-tol, conditional(y < 0.6+tol, 1, 0), 0)
xc2 = conditional(x> 0.3-tol, conditional(x < 0.65+tol, 1, 0), 0)
yc2 = conditional(y> 0.3-tol, conditional(y < 0.65+tol, 1, 0), 0)

mu0.interpolate(xc1*yc1)
mu1.interpolate(xc2*yc2)

mesh = RelabeledMesh(mesh, [mu0,mu1], [100,101])

mu0mesh = Submesh(mesh, subdim=2, subdomain_id=100)
mu1mesh = Submesh(mesh, subdim=2, subdomain_id=101)

deg = 1
V = FunctionSpace(mesh, "CG", deg)
Vmu0 = FunctionSpace(mu0mesh, "CG", deg)
Vmu1 = FunctionSpace(mu1mesh, "CG", deg)
W = Vmu0*Vmu1*V*V # f1, f2, F1, F2

dxmu0 = Measure("dx", domain=mu0mesh, intersect_measures=[dx(mesh)])
dxmu1 = Measure("dx", domain=mu1mesh, intersect_measures=[dx(mesh)])
dx0 = dx(mesh)

mu0 = Function(Vmu0).interpolate(1.)
mu1 = Function(Vmu1).interpolate(1.)

mu0.interpolate(mu0/assemble(mu0*dx))
mu1.interpolate(mu1/assemble(mu1*dx))

u = Function(W)
f0, f1, F0, F1 = split(u)
df0, df1, dF0, dF1 = TestFunctions(W)

epsmu0 = eps0*CellDiameter(mu0mesh)**0.5
epsmu1 = eps0*CellDiameter(mu1mesh)**0.5
epsfull = eps0*CellDiameter(mesh)**0.5

eqn = (exp(f0/epsmu0)*F1-1)*df0*mu0*dxmu0(degree=4)
eqn += (exp(f1/epsmu1)*F0-1)*df1*mu1*dxmu1(degree=4)
eqn += (
    dF0*F0 + epsfull*inner(grad(dF0), grad(F0))
    +dF1*F1 + epsfull*inner(grad(dF1), grad(F1))
    )*dx0(degree=4)
eqn -= dF0*f0*mu0*dxmu0
eqn -= dF1*f1*mu1*dxmu1

# need to assign F1,2 with something strictly positive
f0, f1, F0, F1 = u.subfunctions
F0.interpolate(1)
F1.interpolate(1)
f0.interpolate(0)
f1.interpolate(0)

newton = {
    "ksp_type": "gmres",
    "pc_type": "fieldsplit",
    "pc_fieldsplit_type": "multiplicative",
    #f0, f1, F0, F1 is given order
    #F1, f0, F0, f0 is Sinkhorn order
    "ksp_monitor": None,
    "pc_fieldsplit_0_fields": 3,
    "pc_fieldsplit_1_fields": 0,
    "pc_fieldsplit_2_fields": 1,
    "pc_fieldsplit_3_fields": 2,
    "fieldsplit_ksp_type": "preonly",
    "fieldsplit_pc_type": "lu",
    #"fieldsplit_pc_type": "bjacobi",
    #"fieldsplit_sub_pc_type": "ilu"
    }

richardson = {
    "ksp_type": "richardson",
    "ksp_richardson_scale": 2./3.,
    "ksp_max_it": 3,
    "ksp_convergence_test": "skip",
    "pc_type": "fieldsplit",
    "pc_fieldsplit_type": "multiplicative",
    #f0, f1, F0, F1 is given order
    #F1, f0, F0, f0 is Sinkhorn order
    "ksp_monitor": None,
    "pc_fieldsplit_0_fields": 3,
    "pc_fieldsplit_1_fields": 0,
    "pc_fieldsplit_2_fields": 1,
    "pc_fieldsplit_3_fields": 2,
    "fieldsplit_ksp_type": "preonly",
    "fieldsplit_pc_type": "lu"
    }

newtonparameters = {"snes_monitor": None,
                    #"snes_ksp_ew": None,
                    "snes_atol": 0,
                    "snes_stol": 0,
                    "snes_rtol": 1.0e-8,
                    } | newton

fasparameters = {"snes" :
                 {"monitor": None,
                  "rtol": 0,
                  "max_it": 50,
                  "stol": 0,
                  "atol": 1.0e-5,
                  "type": "nrichardson",
                "npc" :
                {"side":"left",
                 "snes":
                 {"type": "fas",
                  "max_it": 1,
                  "fas_type": "multiplicative",
                  "fas_cycles": 1},
                "fas_levels":
                {"snes":
                 {"type": "newtonls",
                  "max_it": 2,
                  "linesearch_type": "basic",
                  } | newton,
                 "fas_coarse":
                 {"snes_type": "newtonls"} | newton}
                 }
                }
            }

prob = NonlinearVariationalProblem(eqn, u)
solver = NonlinearVariationalSolver(prob,
                                    solver_parameters=newtonparameters)
solver.solve()

VTKFile("ot0.pvd").write(f0)
VTKFile("ot1.pvd").write(f1)
